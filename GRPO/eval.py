import argparse, json, os, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import build, extract, FMT

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)  # HF id, merged dir, or LoRA adapter dir
p.add_argument("--name", required=True)
p.add_argument("--n", type=int, default=1319)  # full GSM8K test set
p.add_argument("--bs", type=int, default=64)
p.add_argument("--out", default="results/eval.jsonl")
a = p.parse_args()

if os.path.exists(os.path.join(a.model, "adapter_config.json")):
    from peft import AutoPeftModelForCausalLM
    model = AutoPeftModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    model = model.merge_and_unload()
    base = model.config._name_or_path
else:
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    base = a.model
model = model.cuda().eval()

try:
    tok = AutoTokenizer.from_pretrained(a.model)
except Exception:
    tok = AutoTokenizer.from_pretrained(base)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

ds = build("test").select(range(a.n))
correct = fmt = total_len = 0
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
for i in range(0, len(ds), a.bs):
    batch = ds[i : i + a.bs]
    texts = [tok.apply_chat_template(pr, tokenize=False, add_generation_prompt=True)
             for pr in batch["prompt"]]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=400, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    for g, gold in zip(gen, batch["gold"]):
        text = tok.decode(g, skip_special_tokens=True)
        pred = extract(text)
        correct += int(pred is not None and abs(pred - float(gold)) < 1e-4)
        fmt += int(bool(FMT.match(text)))
        total_len += int((g != tok.pad_token_id).sum())

n = len(ds)
sec = time.time() - t0
res = dict(name=a.name, acc=correct / n, format_rate=fmt / n, mean_tokens=total_len / n, n=n,
           eval_sec=sec, gen_tok_per_sec=total_len / sec, peak_gb=torch.cuda.max_memory_allocated() / 2**30)
print(res)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "a") as f:
    f.write(json.dumps(res) + "\n")
