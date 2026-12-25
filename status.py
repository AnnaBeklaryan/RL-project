"""Training progress at a glance (read-only).

    python status.py            # table: step, latest eval return, speed, ETA per run
    watch -n 60 python status.py

Also writes the same table to logs/status.txt.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "logs" / "runs"
ALL = [(a, "base", s) for a in ("ppo", "sac", "td3") for s in range(5)] + \
      [(a, v, s) for a in ("ppo", "sac", "td3") for v in ("lr_low", "lr_high") for s in range(3)]

extra = sorted(tuple(d.name.rsplit("_s", 1)[0].split("_", 1)) + (int(d.name.rsplit("_s", 1)[1]),)
               for d in RUNS.glob("*_s*") if d.is_dir())
ALL += [j for j in extra if j not in ALL]  # runs added later (e.g. extra seeds)
rows, now = [], time.time()
for a, v, s in ALL:
    name = f"{a}_{v}_s{s}"
    d = RUNS / name
    row = dict(run=name, device="", step=0, eval_return="", steps_per_s="", eta="", state="queued")
    if (d / "config.json").exists():
        cfg = json.loads((d / "config.json").read_text())
        total = cfg["timesteps"]
        row["device"] = cfg["device"]
        mon = d / "0.monitor.csv"
        if mon.exists():
            m = pd.read_csv(mon, comment="#")
            row["step"] = int(m["l"].sum())
            if len(m) >= 3:  # speed over the last few episodes
                k = min(len(m) - 1, 20)
                rate = m["l"].iloc[-k:].sum() / max(m["t"].iloc[-1] - m["t"].iloc[-k - 1], 1e-6)
                row["steps_per_s"] = f"{rate:.0f}"
                row["eta"] = f"{(total - row['step']) / rate / 3600:.1f} h"
        if (d / "evaluations.npz").exists():
            ev = np.load(d / "evaluations.npz")
            row["eval_return"] = f"{ev['results'][-1].mean():.0f}"
        if (d / "done.txt").exists():
            row.update(state="done", step=total, eta="")
        else:
            stale = mon.exists() and now - mon.stat().st_mtime > 900
            row["state"] = "stalled?" if stale else "running"
    rows.append(row)

df = pd.DataFrame(rows)
summary = (f"{time.strftime('%Y-%m-%d %H:%M')}  done {sum(df.state == 'done')}/{len(df)}, "
           f"running {sum(df.state == 'running')}, queued {sum(df.state == 'queued')}")
text = summary + "\n\n" + df.to_string(index=False) + "\n"
print(text)
(ROOT / "logs" / "status.txt").write_text(text)
