# HalfCheetah-v5: PPO vs SAC vs TD3

Reinforcement learning course project. We train three algorithms from
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (PPO, SAC, TD3) on the MuJoCo
task `HalfCheetah-v5` (Gymnasium) and compare them over several random seeds. We also run a
small learning-rate sweep for each algorithm.

Authors: Anna Beklaryan, Nane Hakhverdyan

## What was run

- **Main comparison:** the base config of each algorithm, 5 seeds (0–4), 1,000,000 steps each.
- **Learning-rate sweep:** `lr_low` = base LR / 3 and `lr_high` = base LR × 3, with 3 seeds (0–2) each.
- **Total:** 3 algorithms × (5 + 2 × 3) = **33 runs**, all of them finished.
- **Base hyperparameters:** the RL Baselines3 Zoo tuned values for HalfCheetah. They are listed in `train.py` and
  saved for every run in `logs/runs/<run>/config.json`. Base learning rates: PPO 2.06e-5, SAC 3e-4, TD3 1e-3.
- **Evaluation:** every 10,000 steps, 10 deterministic episodes on a separate evaluation env
  (seed + 10000).
- **Metrics:** Final = mean of the last 5 evaluations (960k–1M steps), Best = highest evaluation,
  AUC = mean of all evaluations (sample efficiency). ± is the std across seeds.

## Results

| Algorithm | Variant | Seeds | Final       | Best        | AUC         |
|-----------|---------|------:|-------------|-------------|-------------|
| PPO       | base    | 5 | 5868 ± 412  | 6054 ± 505  | 4735 ± 209  |
| PPO       | lr_high | 3 | 4556 ± 94   | 5437 ± 97   | 4218 ± 178  |
| PPO       | lr_low  | 3 | 5062 ± 704  | 5151 ± 758  | 3759 ± 788  |
| SAC       | base    | 5 | 10511 ± 752 | 10683 ± 810 | 8372 ± 465  |
| SAC       | lr_high | 3 | 11693 ± 311 | 11975 ± 267 | 9781 ± 424  |
| SAC       | lr_low  | 3 | 7590 ± 988  | 7667 ± 1012 | 5612 ± 412  |
| TD3       | base    | 5 | 9786 ± 1335 | 9941 ± 1342 | 7967 ± 1094 |
| TD3       | lr_high | 3 | 8860 ± 1025 | 9314 ± 1226 | 7668 ± 729  |
| TD3       | lr_low  | 3 | 10514 ± 208 | 10698 ± 184 | 8068 ± 203  |

With base settings, SAC scores highest, then TD3, then PPO. In the sweep, SAC does best with the
higher learning rate, TD3 with the lower one, and PPO with its default (base).

All plots and tables are in `results/`:
- `results_v2.md` / `results_v2.csv`: the table above
- `per_seed_v2.md`: every run, with the steps needed to reach a return of 5,000 and 8,000, and the wall-clock time
- `final_std_v2.md`: population vs sample std
- `curves_base_v2_projector.png`: PPO vs SAC vs TD3 learning curves (mean ± std)
- `lr_sweep_v2_projector.png`: the learning-rate sweep, one panel per algorithm
- `lr_sweep_ppo_v2.png`, `lr_sweep_sac_v2.png`, `lr_sweep_td3_v2.png`: the sweep for each algorithm

Videos of one episode for each trained agent are in `videos_v2/`.

## Folder structure

```
train.py            train one run (one algorithm, variant and seed)
run_all.py          launch all 33 runs in parallel (skips finished runs, resumes interrupted ones)
status.py           progress table while training (step, latest eval return, speed, ETA)
report_outputs.py   final tables and plots -> results/
plot.py             quick plots and table -> results/ (curves_main.png, curves_sweep.png, results.md)
watch.py            open the MuJoCo window and watch a trained agent (live only, nothing saved)
record_video.py     record an MP4 of a trained agent for the presentation -> videos_v2/
requirements.txt    exact package versions
logs/runs/<algo>_<variant>_s<seed>/
    tb/               TensorBoard logs
    evaluations.npz   evaluation returns (used for the plots)
    0.monitor.csv     training episode returns
    config.json       hyperparameters used
    final_model.zip   trained policy (+ vecnormalize.pkl for PPO)
    stdout.txt        console output
logs_launcher.txt   start and finish time of every run
results/            final tables and plots
videos_v2/          presentation videos and still frames
notes/              facts_v2.md (full setup details), baseline_reference.md
```

## Install

Tested on Linux with Python 3.13, PyTorch 2.11 (CUDA 12.8), Stable-Baselines3 2.9.2,
Gymnasium 1.4.0 and MuJoCo 4.2.0.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`record_video.py` also needs the `ffmpeg` command-line tool.

## How to run

Train a single run:

```bash
python train.py --algo sac --variant base --seed 0 --timesteps 1000000
```

Run all 33 experiments in parallel. Finished runs are skipped, and an interrupted run continues
from its last 50k-step checkpoint:

```bash
python run_all.py --timesteps 1000000 --seeds 0 1 2 3 4 --workers 24
```

Check progress during training:

```bash
python status.py
```

Open TensorBoard, then go to http://localhost:6006:

```bash
tensorboard --logdir logs/runs
```

Make the final tables and plots in `results/`:

```bash
python report_outputs.py
```

Watch a trained agent in the simulator:

```bash
python watch.py --run sac_base_s0
```

Record a presentation video:

```bash
python record_video.py --run sac_base_s1
```

## Reference

The baseline we compare against is described in `notes/baseline_reference.md`. No code was
copied from it.
