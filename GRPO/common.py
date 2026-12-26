import re
from datasets import load_dataset

SYSTEM = (
    "Solve the math problem. Think step by step inside <reasoning></reasoning>, "
    "then put only the final number inside <answer></answer>."
)
FMT = re.compile(r"^\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$", re.S)
ANS = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S)


def to_num(s):
    s = s.replace(",", "").replace("$", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m[-1]) if m else None


def extract(text):
    m = ANS.findall(text)
    return to_num(m[-1]) if m else None


def build(split):
    """GSM8K -> conversational prompt/completion + gold answer."""
    ds = load_dataset("openai/gsm8k", "main", split=split)

    def f(ex):
        body, gold = ex["answer"].split("####")
        body = re.sub(r"<<.*?>>", "", body).strip()  # drop calculator annotations
        gold = gold.strip().replace(",", "")
        return {
            "prompt": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": ex["question"]},
            ],
            "completion": [
                {"role": "assistant",
                 "content": f"<reasoning>{body}</reasoning>\n<answer>{gold}</answer>"}
            ],
            "gold": gold,
        }

    return ds.map(f, remove_columns=ds.column_names)


# ---- verifiable rewards (TRL signature: completions + dataset columns as kwargs) ----
def correctness_reward(completions, gold, **kw):
    out = []
    for c, g in zip(completions, gold):
        p = extract(c[0]["content"])
        out.append(2.0 if p is not None and abs(p - float(g)) < 1e-4 else 0.0)
    return out


def format_reward(completions, **kw):
    return [0.5 if FMT.match(c[0]["content"]) else 0.0 for c in completions]
