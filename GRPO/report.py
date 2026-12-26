"""usage: python report.py exp4   (reads results/exp4.jsonl and runs/exp4/*/log_history.json)"""
import collections, glob, json, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

exp = sys.argv[1]
rows = [json.loads(l) for l in open(f"results/{exp}.jsonl")]
groups = collections.defaultdict(list)
for r in rows:
    groups[re.sub(r"_s\d+$", "", r["name"])].append(r)

print(f"{exp}\n{'run':<16}{'acc (mean ± std)':>20}{'seeds':>7}{'fmt':>8}{'tokens':>8}{'step_s':>8}{'rollout%':>9}{'peakGB':>8}")
for tag, rs in groups.items():
    acc = np.array([r["acc"] for r in rs])
    print(f"{tag:<16}{acc.mean():>12.3f} ± {acc.std():.3f}{len(rs):>7}"
          f"{np.mean([r['format_rate'] for r in rs]):>8.3f}"
          f"{np.mean([r['mean_tokens'] for r in rs]):>8.0f}", end="")
    ps = [json.load(open(p)) for p in glob.glob(f"runs/{exp}/{tag}_s*/prof.json")]
    if ps:
        rf = [x["rollout_frac_of_step"] for x in ps if "rollout_frac_of_step" in x]
        print(f"{np.mean([x['median_step_sec'] for x in ps]):>8.1f}"
              f"{(100 * np.mean(rf)) if rf else float('nan'):>9.0f}"
              f"{np.mean([x['peak_device_gb'] for x in ps]):>8.1f}")
    else:
        print()

# train reward vs OPTIMIZER STEP, moving average over 10 logged points, mean over seeds
plt.figure(figsize=(7, 4))
for tag in groups:
    curves = []
    for path in glob.glob(f"runs/{exp}/{tag}_s*/log_history.json"):
        h = [x for x in json.load(open(path)) if "reward" in x]
        if not h:
            continue
        s = np.array([x["step"] for x in h], float)
        r = np.array([x["reward"] for x in h], float)
        r = np.convolve(r, np.ones(10) / 10, mode="valid")
        curves.append((s[9:], r))
    if curves:
        grid = np.arange(max(c[0][0] for c in curves), min(c[0][-1] for c in curves) + 1)
        plt.plot(grid, np.mean([np.interp(grid, s, r) for s, r in curves], axis=0), label=tag)
plt.xlabel("optimizer step")
plt.ylabel("mean train reward (smoothed)")
plt.legend()
plt.tight_layout()
plt.savefig(f"results/{exp}_curves.png", dpi=150)
