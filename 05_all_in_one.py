!pip install -q "transformers==4.57.3"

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
ARM, SEED = "E", 0
MICRO = 4            # queries per forward pass (gradients accumulate to 32 per step); lower to 2 if out of memory
RUN = f"{WORK}/runs/{ARM}_seed{SEED}"; os.makedirs(RUN, exist_ok=True)
T = st["train"]; TAU_R = st["E_loss"]["tau_R"] if ARM == "E" else st["D_loss"]["temperature"]
QL, DL = st["C"]["query_max_tokens"], st["C"]["doc_max_tokens"]
keys = sorted(pools, key=int)
if ARM == "E":
    U = json.load(open(WORK + "/data/utility_train.json")); TAU_T = U["tau_T"]
    assert U["pools_file"] == "pools_train.json" and set(U["scores"]) == set(pools)
    teacher = {k: torch.softmax(torch.tensor(U["scores"][k]["u"]) / TAU_T, 0) for k in keys}
    print("tau_T =", TAU_T)
print(ARM, "seed", SEED, "| tau_R", TAU_R, "| run dir", RUN)

# ------------------------------------------------------------
from transformers import get_linear_schedule_with_warmup
torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
rtok, rmodel = load_codesage(st)
sc = Scorer(st)
steps_per_epoch = math.ceil(len(keys) / T["batch_queries"])
total = steps_per_epoch * T["epochs"]
half = math.ceil(steps_per_epoch / 2)
ckpt_steps = sorted({e * steps_per_epoch + s for e in range(T["epochs"]) for s in (half, steps_per_epoch)})
batches = []                      # the full batch order, fixed by the seed (identical for D and E)
for e in range(T["epochs"]):
    order = keys[:]; random.Random(SEED * 1000 + e).shuffle(order)
    batches += [order[i:i + T["batch_queries"]] for i in range(0, len(order), T["batch_queries"])]
assert len(batches) == total
opt = torch.optim.AdamW(rmodel.parameters(), lr=T["lr"])
sched = get_linear_schedule_with_warmup(opt, int(T["warmup"] * total), total)
use_scaler = amp_dtype() == torch.float16
scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
print(f"{total} steps ({steps_per_epoch} per epoch), evaluations at steps {ckpt_steps}")

# ------------------------------------------------------------
dev_ann = [r for r in dev if gold_of(r)]
def evaluate(step):
    D = encode_all(rmodel, rtok, doc_texts, DL)
    out = {"step": step, "epoch": round(step / steps_per_epoch, 2)}
    for name, rows in (("dev", dev), ("test", test)):
        Q = encode_all(rmodel, rtok, [r["nl"] for r in rows], QL)
        out[f"{name}_top100"] = topk_ids(Q, D, doc_ids)
    out["val_recall"] = retrieval_metrics(dev, out["dev_top100"])
    prompts = [harness.build_prompt(sc.tok, st, r["nl"], [(d, corpus[d]) for d in p[:st["k"]]]) for r, p in zip(dev, out["dev_top100"])]
    out["val_loglik"] = float(np.mean(sc.loglik(prompts, [r["cmd"] for r in dev], bs=16)))
    json.dump(out, open(f"{RUN}/ckpt_step{step:04d}.json", "w"))
    print(f"step {step} (epoch {out['epoch']}): val R@10 {out['val_recall']['R@10']} | val loglik {out['val_loglik']:.4f}")
    return out

start = 0
if os.path.exists(RUN + "/resume.pt"):
    s = torch.load(RUN + "/resume.pt", map_location="cuda", weights_only=False)
    rmodel.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"])
    start = s["step"]; print("resumed at step", start)
else:
    e0 = evaluate(0)
    print("step 0 is frozen C: val R@10 should be close to 17.80 (notebook 02)")
    assert abs(e0["val_recall"]["R@10"] - 17.80) < 1.0, "step-0 model does not match frozen C; tell Claude"

# ------------------------------------------------------------
def query_loss(k, qv, dv):
    logits = (dv @ qv) / TAU_R
    if ARM == "D":
        pos = torch.tensor(pools[k]["annotated"], device="cuda")
        return -(torch.logsumexp(logits[pos], 0) - torch.logsumexp(logits, 0))
    p_t = teacher[k].to("cuda")
    return (p_t * (torch.log(p_t + 1e-30) - torch.log_softmax(logits, 0))).sum()

rmodel.train(); t0 = time.time(); log = []
for step in range(start, total):
    batch = batches[step]; opt.zero_grad(set_to_none=True); tot = 0.0
    for m in range(0, len(batch), MICRO):
        ks = batch[m:m + MICRO]
        uniq = list(dict.fromkeys(d for k in ks for d in pools[k]["docs"])); pos_of = {d: i for i, d in enumerate(uniq)}
        with torch.autocast("cuda", dtype=amp_dtype()):
            qe = embed(rmodel, rtok, [train[int(k)]["nl"] for k in ks], QL)
            de = embed(rmodel, rtok, [corpus[d] for d in uniq], DL)
        loss = sum(query_loss(k, qe[i], de[[pos_of[d] for d in pools[k]["docs"]]]) for i, k in enumerate(ks)) / len(batch)
        scaler.scale(loss).backward(); tot += loss.item()
    scaler.step(opt); scaler.update(); sched.step(); log.append(tot)
    if (step + 1) % 10 == 0: print(f"step {step + 1}/{total} loss {np.mean(log[-10:]):.4f} | {time.time() - t0:.0f}s")
    if step + 1 in ckpt_steps:
        evaluate(step + 1); rmodel.train()
    if (step + 1) % steps_per_epoch == 0 and step + 1 < total:   # resume point once per epoch (about 1.5 GB on Drive)
        torch.save({"model": rmodel.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": step + 1}, RUN + "/resume.pt")
        json.dump(log, open(f"{RUN}/train_loss_from_step{start}.json", "w"))
print("training done")

# ------------------------------------------------------------
# Selection uses validation only. Primary = final epoch; the two rules are sensitivity analyses.
cks = [json.load(open(f"{RUN}/ckpt_step{s:04d}.json")) for s in ckpt_steps]
for c in cks: print(f"epoch {c['epoch']:>4}: val R@10 {c['val_recall']['R@10']:6.2f} | val loglik {c['val_loglik']:.4f}")
sel_recall = max(cks, key=lambda c: c["val_recall"]["R@10"])["step"]
sel_loglik = max(cks, key=lambda c: c["val_loglik"])["step"]
summary = {"arm": ARM, "seed": SEED, "primary_step": total, "selected_by_val_recall10": sel_recall, "selected_by_val_loglik": sel_loglik,
           "val": [{"step": c["step"], "epoch": c["epoch"], "R@10": c["val_recall"]["R@10"], "loglik": c["val_loglik"]} for c in cks],
           "tau_R": TAU_R, "tau_T": TAU_T if ARM == "E" else None, "gpu": gpu, "train_minutes": round((time.time() - t0) / 60, 1)}
json.dump(summary, open(RUN + "/summary.json", "w"), indent=2)
torch.save({k: v.half() for k, v in rmodel.state_dict().items()}, RUN + "/final_model_fp16.pt")
if os.path.exists(RUN + "/resume.pt"): os.remove(RUN + "/resume.pt")   # 1.5 GB; not needed once finished
print(json.dumps({k: v for k, v in summary.items() if k != "val"}, indent=2))
