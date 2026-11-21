"""Sweep settings for the CodeT5-base (off-shelf) row of DocPrompting Table 4 (CoNaLa dev).

One embedding pass per (tokenizer, document text, max length). Each pass yields every
(layer, pooling) at once; normalization is applied afterwards. Recall uses the authors'
procedure: results keyed by question id (later lines overwrite), empty gold counts as 1.

Run from the repo root; see codet5_offshelf_sweep/README.md.
"""
import argparse, hashlib, json, os, platform, sys, time
import numpy as np
import torch
import transformers
from transformers import T5EncoderModel, RobertaTokenizer, RobertaTokenizerFast

PAPER = {1: 4.60, 5: 8.63, 10: 12.25, 20: 18.46}
KS = (1, 5, 10, 20)
MODEL = "Salesforce/codet5-base"

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="docprompting_data/conala")
ap.add_argument("--zip", default="docprompting_data.zip", help="authors' data zip; hashed into the results if present")
ap.add_argument("--tok", choices=("slow", "fast_prefix", "fast"), required=True)
ap.add_argument("--docs", choices=("firstpara", "full"), required=True)
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
ap.add_argument("--bs", type=int, default=64)
args = ap.parse_args()

dev = torch.device(args.device)
D = args.data
read = lambda p: [l.strip() for l in open(p, encoding="utf-8")]

q_ids, q_txt = read(f"{D}/conala_nl.id"), read(f"{D}/conala_nl.txt")
fp_ids, fp_txt = read(f"{D}/python_manual_firstpara.tok.id"), read(f"{D}/python_manual_firstpara.tok.txt")
authors_dev = json.load(open(f"{D}/cmd_dev.oracle_man.full.json"))
gold = [x["oracle_man"] for x in authors_dev]

if args.docs == "firstpara":
    d_ids, d_txt = fp_ids, fp_txt
    pools = {"fp30755": np.arange(len(d_ids))}
else:
    full = json.load(open(f"{D}/conala_docs.json"))
    d_ids = list(full)
    d_txt = [full[k].strip() for k in d_ids]
    pos = {k: i for i, k in enumerate(d_ids)}
    pools = {"all34003": np.arange(len(d_ids)), "fp30755": np.array([pos[k] for k in fp_ids])}

# Authors' procedure: dict keyed by question id, later lines overwrite earlier ones.
last_line = {}
for i, qid in enumerate(q_ids):
    last_line[qid] = i
q_lines = sorted(set(last_line[x["question_id"]] for x in authors_dev))
q_row = {ln: r for r, ln in enumerate(q_lines)}
dev_rows = [q_row[last_line[x["question_id"]]] for x in authors_dev]

if args.tok == "slow":
    tok = RobertaTokenizer.from_pretrained(MODEL)                                  # run_inference.py
elif args.tok == "fast_prefix":
    tok = RobertaTokenizerFast.from_pretrained(MODEL, add_prefix_space=True)       # run_train.py
else:
    tok = RobertaTokenizerFast.from_pretrained(MODEL)
model = T5EncoderModel.from_pretrained(MODEL).eval().to(dev)
ln_final = model.encoder.final_layer_norm
NL = len(model.encoder.block)

POOLS = ["mean", "mean_nospecial", "first", "last"]
CONFIGS = [(L, p) for L in range(1, NL + 1) for p in ("mean", "mean_nospecial")] + [(NL, "first"), (NL, "last")]


@torch.no_grad()
def embed(texts):
    ids = [tok(t, add_special_tokens=True, max_length=args.max_len, truncation=True)["input_ids"] for t in texts]
    lens = np.array([len(x) for x in ids])
    order = np.argsort(lens, kind="stable")
    out = {c: np.zeros((len(texts), model.config.d_model), dtype=np.float32) for c in CONFIGS}
    for s in range(0, len(order), args.bs):
        rows = order[s:s + args.bs]
        w = int(lens[rows].max())
        x = torch.full((len(rows), w), tok.pad_token_id, dtype=torch.long)
        m = torch.zeros((len(rows), w), dtype=torch.long)
        for r, i in enumerate(rows):
            x[r, :lens[i]] = torch.tensor(ids[i])
            m[r, :lens[i]] = 1
        x, m = x.to(dev), m.to(dev)
        hs = model(input_ids=x, attention_mask=m, output_hidden_states=True).hidden_states  # 13: emb, blocks 1..11 (pre-LN), final LN(block 12)
        L_t = torch.tensor(lens[rows], device=dev)
        keep = m.unsqueeze(-1).float()
        inner = keep.clone()
        inner[:, 0] = 0
        inner[torch.arange(len(rows), device=dev), L_t - 1] = 0
        for L in range(1, NL + 1):
            h = hs[L] if L == NL else ln_final(hs[L])   # same as dropping blocks after L (authors' --num_layers)
            for p in ("mean", "mean_nospecial"):
                if (L, p) not in out:
                    continue
                k = keep if p == "mean" else inner
                out[(L, p)][rows] = ((h * k).sum(1) / k.sum(1).clamp(min=1)).cpu().numpy()
            if L == NL:
                out[(L, "first")][rows] = h[:, 0].cpu().numpy()
                out[(L, "last")][rows] = h[torch.arange(len(rows), device=dev), L_t - 1].cpu().numpy()
    return out, lens


def recall(pred):
    res = {}
    for k in KS:
        tot = 0.0
        for g, p in zip(gold, pred):
            tot += 1.0 if not g else sum(o in p[:k] for o in g) / len(g)
        res[k] = round(100 * tot / len(gold), 2)
    return res


t0 = time.time()
q_emb, q_lens = embed([q_txt[i] for i in q_lines])
t1 = time.time()
d_emb, d_lens = embed(d_txt)
t2 = time.time()
print(f"[{args.tok} {args.docs} max_len={args.max_len}] embed queries {t1-t0:.0f}s docs {t2-t1:.0f}s "
      f"| docs truncated: {(d_lens >= args.max_len).sum()}", flush=True)

results = []
for (L, p) in CONFIGS:
    for norm in (False, True):
        q = torch.from_numpy(q_emb[(L, p)])
        d = torch.from_numpy(d_emb[(L, p)])
        if norm:
            q = q / q.norm(dim=1, keepdim=True)
            d = d / d.norm(dim=1, keepdim=True)
        for pool_name, idx in pools.items():
            sc = q @ d[idx].T
            top = sc.topk(20, dim=1).indices.numpy()
            pred_rows = [[d_ids[idx[j]] for j in top[r]] for r in range(len(q_lines))]
            pred = [pred_rows[r] for r in dev_rows]
            rec = recall(pred)
            dist = max(abs(rec[k] - PAPER[k]) for k in KS)
            results.append({"tok": args.tok, "docs": args.docs, "pool_set": pool_name, "max_len": args.max_len,
                            "layer": L, "pooling": p, "normalize": norm, "recall": rec, "max_abs_diff": round(dist, 2),
                            "top10_dev": [x[:10] for x in pred] if (L == NL and p == "mean") else None})

environment = {
    "model": MODEL, "model_revision": getattr(model.config, "_commit_hash", None),
    "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
    "python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor(),
    "device": args.device,
    "authors_data_zip_sha256": hashlib.sha256(open(args.zip, "rb").read()).hexdigest() if os.path.exists(args.zip) else None,
}
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump({"paper": PAPER, "args": vars(args), "environment": environment, "embed_seconds": round(t2 - t0, 1),
           "num_queries_embedded": len(q_lines), "num_documents": len(d_ids), "results": results},
          open(args.out, "w"), indent=1)
for r in sorted(results, key=lambda r: r["max_abs_diff"])[:5]:
    print(f"  L{r['layer']:>2} {r['pooling']:<15} norm={int(r['normalize'])} {r['pool_set']:<9} "
          f"R@1/5/10/20 = {r['recall'][1]:5.2f} {r['recall'][5]:5.2f} {r['recall'][10]:5.2f} {r['recall'][20]:5.2f}  "
          f"max|diff|={r['max_abs_diff']}")
base = next(r for r in results if r["layer"] == NL and r["pooling"] == "mean" and not r["normalize"] and r["pool_set"] == "fp30755")
print(f"  baseline (L12 mean, unnormalized): {base['recall']}")
