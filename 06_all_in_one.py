!pip install -q "transformers==4.57.3" sacrebleu

# ------------------------------------------------------------
import os, sys, json, time, math, random, importlib
from google.colab import drive
drive.mount("/content/drive")
WORK = "/content/drive/MyDrive/10723-project"
LIB = r'''
import os, json, math, random, time
import numpy as np, torch, torch.nn.functional as F

def gold_of(r):
    g = []
    for x in r["oracle_man"]:
        if x not in g: g.append(x)
    return g

def amp_dtype():
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

# ---------- retriever (CodeSage-small-v2, mean-pooled, unit-normalized; same as notebook 02) ----------
def load_codesage(st):
    import transformers.modeling_utils as _mu
    from transformers.pytorch_utils import Conv1D as _Conv1D
    if not hasattr(_mu, "Conv1D"): _mu.Conv1D = _Conv1D
    from transformers import AutoModel, AutoTokenizer
    mid = st["C"]["model"]
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True, add_eos_token=True)
    model = AutoModel.from_pretrained(mid, trust_remote_code=True).cuda()
    return tok, model

def embed(model, tok, texts, max_len):
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
    h = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])[0]
    if h.dim() == 3:
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        h = (h * m).sum(1) / m.sum(1)
    return F.normalize(h.float(), dim=-1)

@torch.no_grad()
def encode_all(model, tok, texts, max_len, bs=512):
    was = model.training; model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = torch.empty(len(texts), 1024, device="cuda")
    with torch.autocast("cuda", dtype=amp_dtype()):
        for b in range(0, len(texts), bs):
            idx = order[b:b + bs]
            e = embed(model, tok, [texts[i] for i in idx], max_len)
            if out.shape[1] != e.shape[1]: out = torch.empty(len(texts), e.shape[1], device="cuda")
            out[torch.tensor(idx, device="cuda")] = e
    model.train(was)
    return out

def topk_ids(Q, D, doc_ids, k=100):
    idx = (Q @ D.T).topk(k, dim=1).indices.cpu().numpy()
    return [[doc_ids[j] for j in row] for row in idx]

def retrieval_metrics(rows, preds, ks=(1, 5, 10)):
    rec = {k: [] for k in ks}; nd = []
    for r, p in zip(rows, preds):
        g = gold_of(r)
        if not g: continue
        for k in ks: rec[k].append(sum(x in p[:k] for x in g) / len(g))
        gs = set(g)
        dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(p[:10]) if x in gs)
        idcg = sum(1 / math.log2(i + 2) for i in range(min(len(g), 10)))
        nd.append(dcg / idcg)
    n = len(nd)
    out = {f"R@{k}": round(100 * sum(rec[k]) / n, 2) for k in ks}
    out["NDCG@10"] = round(100 * sum(nd) / n, 2); out["n"] = n
    return out

# ---------- generator scoring: token-averaged log P(reference | prompt) ----------
class Scorer:
    def __init__(self, st):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(st["generator"])
        self.model = AutoModelForCausalLM.from_pretrained(st["generator"], torch_dtype=amp_dtype()).cuda().eval()
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    @torch.no_grad()
    def loglik(self, prompts, targets, bs=32):
        """Mean log-prob per target token. Prompt and target are tokenized separately and concatenated."""
        P = [self.tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        T = [self.tok(t, add_special_tokens=False)["input_ids"] for t in targets]
        assert all(len(t) > 0 for t in T), "empty reference"
        out = [None] * len(P)
        order = sorted(range(len(P)), key=lambda i: len(P[i]) + len(T[i]))
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            L = max(len(P[i]) + len(T[i]) for i in idx)
            ids = torch.full((len(idx), L), self.pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                seq = P[i] + T[i]; ids[r, :len(seq)] = torch.tensor(seq); att[r, :len(seq)] = 1
            h = self.model.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state
            for r, i in enumerate(idx):
                p, t = len(P[i]), len(T[i])
                lp = torch.log_softmax(self.model.lm_head(h[r, p - 1:p + t - 1]).float(), -1)
                out[i] = lp.gather(1, torch.tensor(T[i], device="cuda")[:, None]).mean().item()
        return out
'''
with open(WORK + "/retr_lib.py", "w") as f: f.write(LIB)
sys.path.insert(0, WORK)
import harness, retr_lib
importlib.reload(harness); importlib.reload(retr_lib)
from retr_lib import *
st = json.load(open(WORK + "/settings.json"))
def load_jsonl(n):
    with open(f"{WORK}/data/{n}.jsonl", encoding="utf-8") as f: return [json.loads(l) for l in f]
train, dev, test = load_jsonl("train"), load_jsonl("dev"), load_jsonl("test")
cj = json.load(open(WORK + "/data/corpus.json")); doc_ids, doc_texts = cj["ids"], cj["texts"]
corpus = dict(zip(doc_ids, doc_texts))
pools = json.load(open(WORK + "/data/pools_train.json"))["pools"]
print("train", len(train), "dev", len(dev), "test", len(test), "| pools", len(pools))
assert len(pools) == 1794
gpu = torch.cuda.get_device_name(0); print("GPU:", gpu)

# ------------------------------------------------------------
unit = {str(k): v for k, v in json.load(open(WORK + "/data/unittests.json")).items()}
test_exec = harness.executable_rows(test, unit)
units_h = [dict(unit[str(r["question_id"])], prompt=harness.split_header(unit[str(r["question_id"])]["prompt"])) for r in test_exec]
assert len(units_h) == 96
sc = Scorer(st)
K, TO = st["k"], st["pass_at_1"].get("timeout_s", 10)   # Drive settings from notebook 00 predate this key
def docs_for(ids): return [(d, corpus[d]) for d in ids[:K]]

def evaluate_group(tag, test_top=None, oracle=False):
    path = f"{WORK}/results/06_{tag}.json"
    if os.path.exists(path):
        print(tag, "already done"); return json.load(open(path))
    t0 = time.time()
    if oracle: get = lambda r, i: harness.oracle_docs(r, corpus, K)
    elif test_top is None: get = lambda r, i: []
    else: get = lambda r, i: docs_for(test_top[i])
    pos = {id(r): i for i, r in enumerate(test)}
    hp = [harness.build_prompt(sc.tok, st, r["nl"], get(r, pos[id(r)]), header=u["prompt"]) for r, u in zip(test_exec, units_h)]
    comps = harness.generate(sc.model, sc.tok, hp, st)
    passed = harness.pass_at_1(units_h, comps, timeout=TO)
    pp = [harness.build_prompt(sc.tok, st, r["nl"], get(r, i)) for i, r in enumerate(test)]
    gens = harness.generate(sc.model, sc.tok, pp, st)
    out = {"tag": tag, "pass": sum(passed), "n_exec": len(passed), "pass_at_1": round(100 * sum(passed) / len(passed), 2),
           "bleu": round(harness.bleu(gens, [r["cmd"] for r in test]), 2),
           "ref_loglik": float(np.mean(sc.loglik(pp, [r["cmd"] for r in test], bs=16))),
           "retrieval": retrieval_metrics(test, test_top) if test_top is not None else None,
           "per_example_pass": passed, "completions_pass": comps, "completions_bleu": gens, "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(out, open(path, "w"))
    print(f"{tag}: pass@1 {out['pass']}/96 | BLEU {out['bleu']} | ref loglik {out['ref_loglik']:.4f} | retrieval {out['retrieval']} | {out['minutes']} min")
    return out

# ------------------------------------------------------------
res = {}
res["A"] = evaluate_group("A")
res["oracle"] = evaluate_group("oracle", oracle=True)
for g in ("B", "C"):
    res[g] = evaluate_group(g, json.load(open(f"{WORK}/data/retrieval_{g}_test.json"))["top100"])

# ------------------------------------------------------------
import glob
runs = {}
for d in sorted(glob.glob(WORK + "/runs/*_seed*")):
    if not os.path.exists(d + "/summary.json"): print("not finished, skipped:", d); continue
    s = json.load(open(d + "/summary.json")); name = os.path.basename(d)
    for rule, step in (("final", s["primary_step"]), ("selR10", s["selected_by_val_recall10"]), ("selLL", s["selected_by_val_loglik"])):
        ck = json.load(open(f"{d}/ckpt_step{step:04d}.json"))
        tag = f"{name}_step{step:04d}"
        res[tag] = evaluate_group(tag, ck["test_top100"])
        runs.setdefault(name, {})[rule] = tag
print(json.dumps(runs, indent=1))

# ------------------------------------------------------------
def row(name, r):
    rt = r["retrieval"] or {}
    f = lambda k: f"{rt[k]:6.2f}" if k in rt else "    --"
    return f"{name:22} {f('R@1')} {f('R@5')} {f('R@10')} {f('NDCG@10')} {r['pass_at_1']:6.2f} ({r['pass']:2d}) {r['bleu']:6.2f} {r['ref_loglik']:8.4f}"
print(f"{'group':22} {'R@1':>6} {'R@5':>6} {'R@10':>6} {'NDCG':>6} {'pass@1':>11} {'BLEU':>6} {'loglik':>8}")
for g in ("A", "B", "C"): print(row(g, res[g]))
for name in sorted(runs):
    for rule in ("final", "selR10", "selLL"): print(row(f"{name} {rule}", res[runs[name][rule]]))
print(row("oracle", res["oracle"]))

rng = np.random.default_rng(0)
stats = {}
for s in sorted({n.split("_seed")[1] for n in runs}):
    d, e = runs.get(f"D_seed{s}"), runs.get(f"E_seed{s}")
    if not (d and e): continue
    pd_, pe = np.array(res[d["final"]]["per_example_pass"], int), np.array(res[e["final"]]["per_example_pass"], int)
    diff = pe - pd_
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() * 100 for _ in range(10000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    stats[s] = {"E_only": int((diff == 1).sum()), "D_only": int((diff == -1).sum()), "diff_pp": round(100 * diff.mean(), 2), "ci95": [round(lo, 2), round(hi, 2)],
                "H1_supported": bool((lo > 0 or hi < 0) and 100 * diff.mean() >= 5)}
    print(f"seed {s}: E-only passes {stats[s]['E_only']}, D-only {stats[s]['D_only']}, E-D = {stats[s]['diff_pp']} pp, 95% CI {stats[s]['ci95']} (examples resampled, conditional on this seed), H1 supported: {stats[s]['H1_supported']}")
json.dump({"runs": runs, "stats": stats, "table": {k: {kk: vv for kk, vv in v.items() if not kk.startswith(("per_example", "completions"))} for k, v in res.items()}},
          open(WORK + "/results/06_summary.json", "w"), indent=2)
print("saved results/06_summary.json")
