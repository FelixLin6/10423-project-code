import glob, json, sys
PAPER = {"1": 4.60, "5": 8.63, "10": 12.25, "20": 18.46}
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    rows += json.load(open(f))["results"]
fmt = lambda r: " ".join(f"{r['recall'][k]:6.2f}" for k in ("1", "5", "10", "20"))
print(f"{len(rows)} configurations evaluated\n")
print("Paper:                                                        " + " ".join(f"{v:6.2f}" for v in PAPER.values()))
print("\nSetting the paper describes (last layer, mean over tokens), per variant:")
for r in rows:
    if r["layer"] == 12 and r["pooling"] == "mean":
        print(f"  {r['tok']:<11} {r['docs']:<9} {r['pool_set']:<9} len{r['max_len']:<4} norm={int(r['normalize'])}          {fmt(r)}")
print("\nTraining-script rule (keep the better of normalized / unnormalized at R@10), last layer, mean:")
groups = {}
for r in rows:
    if r["layer"] == 12 and r["pooling"] == "mean":
        groups.setdefault((r["tok"], r["docs"], r["pool_set"], r["max_len"]), []).append(r)
for key, rs in groups.items():
    b = max(rs, key=lambda r: r["recall"]["10"])
    print(f"  {key[0]:<11} {key[1]:<9} {key[2]:<9} len{key[3]:<4} picks norm={int(b['normalize'])}      {fmt(b)}")
print("\nClosest configurations overall (largest miss across R@1/5/10/20):")
for r in sorted(rows, key=lambda r: r["max_abs_diff"])[:8]:
    print(f"  {r['tok']:<11} {r['docs']:<9} {r['pool_set']:<9} len{r['max_len']:<4} L{r['layer']:<2} {r['pooling']:<14} "
          f"norm={int(r['normalize'])} {fmt(r)}  miss {r['max_abs_diff']}")
print("\nWithin 0.1 on all four:", sum(r["max_abs_diff"] <= 0.1 for r in rows))
print("Within 0.1 on R@10 alone:", sum(abs(r["recall"]["10"] - 12.25) <= 0.1 for r in rows))
