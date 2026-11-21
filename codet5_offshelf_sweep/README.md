# CodeT5 encoder, no fine-tuning: searching for the paper's setting

DocPrompting Table 4 (CoNaLa dev, "CodeT5 off-shelf") reports recall@1/5/10/20 = **4.60 / 8.63 / 12.25 / 18.46**.
Our notebook `codet5_base_conala_dev.ipynb`, which runs the authors' inference pipeline with the public
`Salesforce/codet5-base` checkpoint, gets **3.81 / 8.21 / 9.78 / 12.94**. The authors released no output for
this row, so this sweep tries the settings their code allows or the paper leaves open, to see whether any of
them reproduces the row. Evaluation only; nothing is trained.

## Result

No setting reproduces the row. Of 416 settings, none is within 0.1 of all four paper values.

| Setting | R@1 | R@5 | R@10 | R@20 |
|---|---|---|---|---|
| Paper | 4.60 | 8.63 | 12.25 | 18.46 |
| Authors' inference pipeline (notebook) | 3.81 | 8.21 | 9.78 | 12.94 |
| Last layer, mean (what the paper describes), best R@10 over all variants: 32 tokens, training tokenizer | 3.15 | 9.12 | 10.70 | 13.56 |
| Closest overall: layer 1, mean without special tokens, 32 tokens, inference tokenizer | 4.64 | 9.87 | 13.02 | 17.91 |
| Full documents instead of short descriptions, last layer, mean | 1.74 | 3.15 | 3.40 | 3.65 |

The full tables are in `results/codet5_offshelf_sweep/summary.txt`.

## What is varied

| Setting | Values | Where it comes from |
|---|---|---|
| Tokenizer | `slow`: `RobertaTokenizer`; `fast_prefix`: `RobertaTokenizerFast(add_prefix_space=True)` | `run_inference.py` uses the first; `run_train.py` (and the evaluation it runs during training) uses the second |
| Layer | 1 to 12, cut as the authors' `--num_layers` does: output of block L, then the final layer norm | `utils.get_model` |
| Pooling | mean over all tokens including `<s>` and `</s>` (the authors'); mean without them; first token and last token at layer 12 | paper Appendix C says "average of the hidden state of the last layer" |
| Normalization | off / on | `--normalize_embed`; the training-time evaluation keeps whichever gives higher recall@10 |
| Max tokens | 512 / 32 | inference uses the tokenizer's 512; training uses `--max_seq_length 32` |
| Documents | short descriptions (`python_manual_firstpara.tok`, 30,755); full text (`conala_docs.json`), ranked over all 34,003 and over the 30,755 short-description IDs | the authors' data release |

Recall is computed with the authors' procedure, the same as the `authors` column in the notebook: results are
keyed by question id, so later lines overwrite earlier ones, and questions without annotated documents count as 1.

## Rule for a match

A setting counts only if R@1, R@5, R@10 and R@20 are all within 0.1 of the paper. R@10 alone is not enough:
7 settings land within 0.1 of 12.25 on R@10, but all of them miss R@20 by 2.5 to 4.8 points.

## Checks

`results/codet5_offshelf_sweep/checks.txt`, run before the sweep:

- The two tokenizers split every question and document differently (the training one adds a word-start marker to the first word).
- Cutting at layer L this way equals actually dropping the later encoder blocks (difference 0).
- MPS and CPU outputs agree to about 1e-5.

In addition, the inference tokenizer with short descriptions, 512 tokens, layer 12, mean and no normalization
reproduces the notebook exactly: 3.81 / 8.21 / 9.78 / 12.94.

## How to run

From the repo root, with the authors' data unzipped to `docprompting_data/` (the notebooks download the same zip;
its sha256 is recorded in each results file):

```bash
pip install torch "transformers==4.57.3" numpy
bash codet5_offshelf_sweep/run_all.sh
```

The results here were run on an Apple M1 Pro (MPS) with torch 2.15.0 and transformers 4.57.3: about 90 seconds
per short-description pass, about 9 minutes per full-document pass, 25 minutes in total. The device is picked
automatically (CUDA, then MPS, then CPU).

The committed results files come from the first run of `sweep.py`, before three changes that do not touch the
computation: the device default (it was `mps`), the default data path, and the `environment` block saved with
each file. The environment block and repo-relative paths were added to the files afterwards; the recall numbers
are unchanged.
