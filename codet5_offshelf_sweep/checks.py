"""Checks run before the sweep: tokenizer differences, layer cut equals dropping blocks, MPS vs CPU."""
import copy, torch, sys
from transformers import T5EncoderModel, RobertaTokenizer, RobertaTokenizerFast
D = sys.argv[1] if len(sys.argv) > 1 else "docprompting_data/conala"
M = "Salesforce/codet5-base"
slow = RobertaTokenizer.from_pretrained(M)
fastp = RobertaTokenizerFast.from_pretrained(M, add_prefix_space=True)
q = [l.strip() for l in open(f"{D}/conala_nl.txt")]
d = [l.strip() for l in open(f"{D}/python_manual_firstpara.tok.txt")]
for t in q[:2] + d[:1]:
    print(slow.convert_ids_to_tokens(slow(t)["input_ids"])[:6], "|", fastp.convert_ids_to_tokens(fastp(t)["input_ids"])[:6])
print("queries tokenized differently:", sum(slow(t)["input_ids"] != fastp(t)["input_ids"] for t in q), "/", len(q))
print("docs (first 3000) tokenized differently:", sum(slow(t)["input_ids"] != fastp(t)["input_ids"] for t in d[:3000]), "/ 3000")

model = T5EncoderModel.from_pretrained(M).eval()
x = slow(q[:4] + d[:4], padding=True, return_tensors="pt")
with torch.no_grad():
    hs = model(**x, output_hidden_states=True).hidden_states
    for L in (3, 6, 11):
        trunc = copy.deepcopy(model); trunc.encoder.block = torch.nn.ModuleList(trunc.encoder.block[:L])
        diff = (trunc(**x)[0] - model.encoder.final_layer_norm(hs[L])).abs().max().item()
        print(f"layer {L}: truncated model vs final_LN(hidden[{L}]) max diff {diff:.2e}")
    print("layer 12 hidden[12] vs last_hidden_state:", (hs[12] - model(**x)[0]).abs().max().item())
    cpu = model(**x)[0]
    mps = model.to("mps")(**{k: v.to("mps") for k, v in x.items()})[0].cpu()
    print(f"MPS vs CPU max abs diff: {(cpu - mps).abs().max().item():.2e} (values ~{cpu.abs().mean().item():.3f})")
