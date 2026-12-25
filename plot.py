"""Learning curves (mean +- std over seeds) and results tables.

    python plot.py

Reads logs/runs/*/evaluations.npz and writes to results/:
    curves_main.png      PPO vs SAC vs TD3, base configs
    curves_sweep.png     one panel per algorithm, learning-rate variants
    results.csv / results.md
        final  = mean eval return over the last 5 evaluations (last 50k steps)
        best   = best eval return seen during training
        auc    = mean eval return over the whole run (sample efficiency)
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--logdir", default="logs/runs")
p.add_argument("--out", default="results")
p.add_argument("--last-k", type=int, default=5)
args = p.parse_args()
out = Path(args.out)
out.mkdir(exist_ok=True)

COLORS = {"ppo": "#1f77b4", "sac": "#d62728", "td3": "#2ca02c"}
VAR_STYLE = {"base": "-", "lr_low": "--", "lr_high": ":"}

runs = defaultdict(list)  # (algo, variant) -> [(timesteps, mean_returns)]
for f in sorted(Path(args.logdir).glob("*/evaluations.npz")):
    m = re.match(r"(\w+?)_(\w+)_s(\d+)$", f.parent.name)
    if not m:
        continue
    d = np.load(f)
    runs[(m[1], m[2])].append((d["timesteps"], d["results"].mean(axis=1)))


def stack(curves):
    n = min(len(t) for t, _ in curves)  # align unfinished runs to the shortest
    return curves[0][0][:n], np.stack([r[:n] for _, r in curves])


def draw(ax, key, color, ls, label):
    t, R = stack(runs[key])
    mu, sd = R.mean(0), R.std(0)
    ax.plot(t, mu, ls, color=color, label=f"{label} (n={len(R)})")
    ax.fill_between(t, mu - sd, mu + sd, color=color, alpha=0.15)


# main comparison
fig, ax = plt.subplots(figsize=(8, 5))
for algo in ["ppo", "sac", "td3"]:
    if (algo, "base") in runs:
        draw(ax, (algo, "base"), COLORS[algo], "-", algo.upper())
ax.set(xlabel="environment steps", ylabel="eval return (10 episodes, deterministic)",
       title="HalfCheetah-v5: mean ± std over seeds")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(out / "curves_main.png", dpi=150)

# sweep
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
for ax, algo in zip(axes, ["ppo", "sac", "td3"]):
    for v, ls in VAR_STYLE.items():
        if (algo, v) in runs:
            draw(ax, (algo, v), COLORS[algo], ls, v)
    ax.set(title=f"{algo.upper()} learning-rate sweep", xlabel="environment steps")
    ax.grid(alpha=0.3)
    ax.legend()
axes[0].set_ylabel("eval return")
fig.tight_layout()
fig.savefig(out / "curves_sweep.png", dpi=150)

# table
rows = []
for (algo, v), curves in sorted(runs.items()):
    t, R = stack(curves)
    final = R[:, -args.last_k:].mean(1)
    best = R.max(1)
    auc = R.mean(1)
    rows.append(dict(algo=algo.upper(), variant=v, seeds=len(R), steps=int(t[-1]),
                     final=f"{final.mean():.0f} ± {final.std():.0f}",
                     best=f"{best.mean():.0f} ± {best.std():.0f}",
                     auc=f"{auc.mean():.0f} ± {auc.std():.0f}"))
df = pd.DataFrame(rows)
df.to_csv(out / "results.csv", index=False)
(out / "results.md").write_text(df.to_markdown(index=False) + "\n")
print(df.to_string(index=False))
