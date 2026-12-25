"""Report outputs for the v2 (independent) version, from logs/runs.

    python report_outputs.py

Writes to results/:
    results_v2.md / results_v2.csv     mean ± std table (population std) per configuration
    per_seed_v2.md                     per-seed final/best/AUC, steps to 5,000 and 8,000, device, wall-clock
    curves_base_v2_projector.png       base learning curves, large text
    lr_sweep_v2_projector.png          wide learning-rate sweep figure, large text
    lr_sweep_<algo>_v2.png             one sweep figure per algorithm (same y-axis)
    final_std_v2.md                    population vs sample std of the final return
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RUNS, OUT = ROOT / "logs" / "runs", ROOT / "results"
OUT.mkdir(exist_ok=True)
ALGOS = ["ppo", "sac", "td3"]
COLORS = {"ppo": "#1f77b4", "sac": "#d62728", "td3": "#2ca02c"}
STYLES = {"lr_low": ":", "base": "-", "lr_high": "--"}
LAST_K = 5

runs = defaultdict(list)  # (algo, variant) -> [(seed, dir, timesteps, mean return per eval)]
for d in sorted(RUNS.iterdir()):
    m = re.match(r"(ppo|sac|td3)_(base|lr_low|lr_high)_s(\d+)$", d.name)
    if m and (d / "evaluations.npz").exists():
        ev = np.load(d / "evaluations.npz")
        runs[(m[1], m[2])].append((int(m[3]), d, ev["timesteps"], ev["results"].mean(1)))


def stack(lst):
    n = min(len(t) for _, _, t, _ in lst)  # unfinished runs: cut to the shortest
    return lst[0][2][:n], np.stack([r[:n] for *_, r in lst])


def first_step(t, r, th):
    i = np.where(r >= th)[0]
    return int(t[i[0]]) if len(i) else None


# tables
rows, seed_rows = [], []
for (a, v), lst in sorted(runs.items()):
    t, R = stack(lst)
    final, best, auc = R[:, -LAST_K:].mean(1), R.max(1), R.mean(1)
    rows.append({"Algorithm": a.upper(), "Variant": v, "Seeds": len(R), "Steps": int(t[-1]),
                 "Final": f"{final.mean():.0f} ± {final.std():.0f}",
                 "Best": f"{best.mean():.0f} ± {best.std():.0f}",
                 "AUC": f"{auc.mean():.0f} ± {auc.std():.0f}",
                 "final_mean": final.mean(), "final_std": final.std()})
    for seed, d, tt, r in sorted(lst):
        done = d / "done.txt"
        s5, s8 = first_step(tt, r, 5000), first_step(tt, r, 8000)
        seed_rows.append({"Run": f"{a}_{v}", "Seed": seed,
                          "Device": json.loads((d / "config.json").read_text())["device"],
                          "Final": round(r[-LAST_K:].mean()), "Best": round(r.max()),
                          "AUC": round(r.mean()),
                          "Steps to 5,000": f"{s5:,}" if s5 else "never",
                          "Steps to 8,000": f"{s8:,}" if s8 else "never",
                          "Wall-clock (h)": f"{int(done.read_text().split()[0]) / 3600:.2f}"
                          if done.exists() else "running"})
df = pd.DataFrame(rows)
df.drop(columns=["final_mean", "final_std"]).to_csv(OUT / "results_v2.csv", index=False)
(OUT / "results_v2.md").write_text(
    "Final = mean of last 5 evals (960k-1M steps); Best = max eval; AUC = mean of all evals.\n"
    "Each eval = 10 deterministic episodes. ± = population std across seeds.\n\n"
    + df.drop(columns=["final_mean", "final_std"]).to_markdown(index=False) + "\n")
(OUT / "per_seed_v2.md").write_text(pd.DataFrame(seed_rows).to_markdown(index=False) + "\n")
std_rows = []
for (a, v), lst in sorted(runs.items()):
    f = stack(lst)[1][:, -LAST_K:].mean(1)
    std_rows.append({"Config": f"{a}_{v}", "Seeds": len(f), "Mean": round(f.mean()),
                     "Pop. std": round(f.std(ddof=0)),
                     "Sample std": round(f.std(ddof=1)) if len(f) > 1 else "n/a"})
(OUT / "final_std_v2.md").write_text(
    "Final return per configuration: population std (ddof=0, used in tables/plots) vs sample std (ddof=1).\n\n"
    + pd.DataFrame(std_rows).to_markdown(index=False) + "\n")
print(df.drop(columns=["final_mean", "final_std"]).to_string(index=False))

# projector plots
plt.rcParams.update({"font.size": 20, "axes.titlesize": 24, "axes.labelsize": 22,
                     "legend.fontsize": 18, "xtick.labelsize": 18, "ytick.labelsize": 18,
                     "lines.linewidth": 3})


def band(ax, lst, color, ls, label):
    t, R = stack(lst)
    mu, sd = R.mean(0), R.std(0)
    ax.plot(t / 1e6, mu, ls, color=color, label=f"{label} (n={len(R)})")
    ax.fill_between(t / 1e6, mu - sd, mu + sd, color=color, alpha=0.15)


fig, ax = plt.subplots(figsize=(13, 8))
for a in ALGOS:
    if runs[(a, "base")]:
        band(ax, runs[(a, "base")], COLORS[a], "-", a.upper())
ax.set(xlabel="Environment steps (millions)", ylabel="Evaluation return",
       title="HalfCheetah-v5: mean ± std over seeds")
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "curves_base_v2_projector.png", dpi=150)

fig, axes = plt.subplots(1, 3, figsize=(24, 8), sharey=True)
for ax, a in zip(axes, ALGOS):
    for v, ls in STYLES.items():
        if runs[(a, v)]:
            band(ax, runs[(a, v)], COLORS[a], ls, v)
    ax.set(title=a.upper(), xlabel="Steps (millions)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
axes[0].set_ylabel("Evaluation return")
fig.suptitle("Learning-rate sweep (lr_low = base / 3, lr_high = base × 3)", fontsize=26)
fig.tight_layout()
fig.savefig(OUT / "lr_sweep_v2_projector.png", dpi=150)

for a in ALGOS:  # one sweep image per algorithm
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for v, ls in STYLES.items():
        if runs[(a, v)]:
            band(ax, runs[(a, v)], COLORS[a], ls, v)
    ax.set(title=f"{a.upper()} learning-rate sweep", xlabel="Environment steps (millions)",
           ylabel="Evaluation return", ylim=(-500, 13000))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / f"lr_sweep_{a}_v2.png", dpi=150)
print("written to", OUT)
