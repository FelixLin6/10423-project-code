#!/usr/bin/env bash
# Run from the repo root: bash codet5_offshelf_sweep/run_all.sh
set -euo pipefail
OUT=results/codet5_offshelf_sweep
mkdir -p "$OUT"
python codet5_offshelf_sweep/checks.py 2>&1 | grep -v -i warn | tee "$OUT/checks.txt"
for docs in firstpara full; do
  for tok in slow fast_prefix; do
    for len in 512 32; do
      [ "$docs" = full ] && [ "$len" = 32 ] && continue   # full documents only at 512 tokens
      bs=64; [ "$docs" = full ] && bs=32
      python codet5_offshelf_sweep/sweep.py --tok "$tok" --docs "$docs" --max_len "$len" --bs "$bs" \
        --out "$OUT/${tok}_${docs}_${len}.json" 2>&1 | grep -v -i warn
    done
  done
done
python codet5_offshelf_sweep/summarize.py "$OUT" | tee "$OUT/summary.txt"
