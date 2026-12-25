"""Launch every experiment in parallel; skips runs that already finished.

    python run_all.py --timesteps 1000000 --seeds 0 1 2 3 4 --workers 16

Main comparison: base config of each algorithm on every seed.
Sweep: lr_low / lr_high variants on the first --sweep-seeds seeds.
Interrupted runs resume from their last 50k-step checkpoint when this is rerun.
Per-run console output goes to logs/runs/<name>/stdout.txt.
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--timesteps", type=int, default=1_000_000)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--sweep-seeds", type=int, default=3)
p.add_argument("--algos", nargs="+", default=["sac", "td3", "ppo"])
p.add_argument("--workers", type=int, default=24)
p.add_argument("--logdir", default="logs/runs")
args = p.parse_args()

jobs = []
for algo in args.algos:
    for s in args.seeds:
        jobs.append((algo, "base", s))
for algo in args.algos:
    for variant in ["lr_low", "lr_high"]:
        for s in args.seeds[: args.sweep_seeds]:
            jobs.append((algo, variant, s))


# SAC/TD3: one shared GPU gets slow with many processes, so every second
# off-policy job runs on CPU instead (PPO always uses CPU).
offp = [j for j in jobs if j[0] != "ppo"]
DEVICE = {j: ("cuda" if offp.index(j) % 2 == 0 else "cpu") for j in offp}


def run(job):
    algo, variant, seed = job
    out = Path(args.logdir) / f"{algo}_{variant}_s{seed}"
    if (out / "done.txt").exists():
        return f"skip {out.name}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "train.py", "--algo", algo, "--variant", variant,
           "--seed", str(seed), "--timesteps", str(args.timesteps), "--logdir", args.logdir,
           "--device", DEVICE.get(job, "cpu")]
    t0 = time.time()
    with open(out / "stdout.txt", "a") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    msg = f"{'ok ' if rc == 0 else 'FAIL'} {out.name} ({(time.time() - t0) / 60:.0f} min)"
    print(time.strftime("%H:%M:%S"), msg, flush=True)
    return msg


print(f"{len(jobs)} jobs, {args.workers} at a time", flush=True)
with ThreadPoolExecutor(args.workers) as ex:
    results = list(ex.map(run, jobs))
print("ALL DONE", sum(r.startswith("FAIL") for r in results), "failures", flush=True)
