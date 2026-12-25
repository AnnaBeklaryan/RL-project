# facts_v2: independent version (no code from the aaareeev repository)

Folder on the training PC: `/home/isaac/RL_project_old_backup`. All code was written by us
(Claude, for this project) on 2026-12-19, before the aaareeev repository was looked at as a base;
none of its files or code are included. The only reference to that repo is a text note
(`notes/baseline_reference.md`) that summarises its reported numbers. Training started 2026-12-25 14:53 (UTC+4).
Results and per-seed tables are added when the runs finish (see the end of this file).

## Experiment
- Environment: Gymnasium `HalfCheetah-v5`, default settings (17-dim observation, 6-dim action in [-1, 1], 1,000-step episodes, no early termination).
- Algorithms: PPO, SAC and TD3 from Stable-Baselines3 2.9.2 (the algorithms themselves are not re-implemented).
- Budget: 1,000,000 environment steps per run, the same for every run.
- Seeds: base settings on seeds 0-4 (5 seeds); lr_low and lr_high on seeds 0-2 (3 seeds).
- Runs: 3 algorithms × (5 base + 3 lr_low + 3 lr_high) = **33 runs**. No extra seeds for the winning sweep settings in this version.
- Seeding: `seed` goes to the SB3 model and the training env; the evaluation env uses seed + 10,000.
- Parallelism: up to 24 runs at a time on one PC; base runs are queued first. Each process uses 1 PyTorch CPU thread. PPO always trains on the CPU; SAC/TD3 runs alternate between GPU and CPU (device per run is stored in its `config.json`).

## Learning rates
| Algo | lr_low (base / 3) | base | lr_high (base × 3) |
|---|---|---|---|
| PPO | 6.878e-06 | 2.0633e-05 | 6.190e-05 |
| SAC | 1e-04 | 3e-04 | 9e-04 |
| TD3 | 3.333e-04 | 1e-03 | 3e-03 |
Only the learning rate changes between variants. It is constant during training (no schedule).

## Hyperparameters as run (set in `train.py`, others are SB3 2.9.2 defaults)
**PPO**, using the RL Baselines3 Zoo tuned HalfCheetah values:
- n_steps 512, batch_size 64, n_epochs 20, gamma 0.98, gae_lambda 0.92, clip_range 0.1, ent_coef 0.000401762, vf_coef 0.58096, max_grad_norm 0.8
- SB3 defaults: advantage normalisation on, no target_kl, no gSDE, Adam optimizer
- Policy: separate actor and critic MLPs [256, 256] with ReLU; Gaussian policy with state-independent log-std, initialised at -2; orthogonal init off
- 1 training env; VecNormalize on observations and rewards (reward discount 0.98, clip 10, eps 1e-8). The eval env uses the frozen training statistics and no reward normalisation.

**SAC**:
- set: learning_starts 10,000, buffer_size 1e6, batch_size 256, gamma 0.99, tau 0.005
- SB3 defaults: train_freq 1 step, gradient_steps 1, ent_coef "auto" (learned), target_entropy = -6 (= -action dim), target_update_interval 1, no gSDE, Adam
- Networks (default): actor [256, 256] ReLU, tanh-squashed Gaussian; 2 Q-networks [256, 256] plus target copies
- 1 training env, no normalisation

**TD3**:
- set: learning_starts 10,000, buffer_size 1e6, batch_size 256, gamma 0.99, tau 0.005, exploration noise NormalActionNoise(0, 0.1) on each of the 6 action dims
- SB3 defaults: train_freq 1, gradient_steps 1, policy_delay 2, target_policy_noise 0.2, target_noise_clip 0.5, Adam
- Networks (SB3 TD3 default): actor [400, 300] ReLU with tanh output; 2 Q-networks [400, 300] plus target actor and critics
- 1 training env, no normalisation

## Evaluation protocol
- SB3 `EvalCallback` every 10,000 training steps (100 evaluations per run), 10 episodes each.
- Deterministic actions (policy mean, no exploration noise), on a separate env with its own seed.
- Reported returns are raw environment returns (no normalisation).
- Saved per run in `evaluations.npz` and in TensorBoard (`eval/mean_reward`).

## Metrics (`plot.py`)
- Per evaluation: mean return over the 10 episodes.
- **Final** (per seed): mean of the last 5 evaluations (steps 960k to 1M).
- **Best** (per seed): maximum evaluation.
- **AUC** (per seed): mean of all 100 evaluations, used as a sample-efficiency measure.
- Tables show mean ± std across seeds, where **std is the population std (numpy ddof = 0)**. Shaded plot bands show the same quantity.

## File structure
```
train.py        one run: --algo ppo|sac|td3 --variant base|lr_low|lr_high --seed N (configs are defined in this file)
run_all.py      launches all 33 runs in parallel, skips finished ones and resumes from checkpoints
plot.py         mean ± std curves, sweep figure, results.csv / results.md  -> results/
status.py       progress table (step, eval return, speed, ETA)
watch.py        live MuJoCo viewer for a trained run (saves no video)
requirements.txt, README.md, notes/baseline_reference.md
logs/runs/<algo>_<variant>_s<seed>/
    config.json, evaluations.npz, 0.monitor.csv, tb/ (TensorBoard), final_model.zip (+ vecnormalize.pkl for PPO), done.txt
```

## Versions and hardware
- Python 3.13.9, stable-baselines3 2.9.2, gymnasium 1.4.0, mujoco 4.2.0, torch 2.11.0+cu128
- Intel Core i9-14900K (24 cores / 32 threads), 125 GB RAM, NVIDIA RTX 5080 16 GB

## Differences from the RL_project version
- **Same:** environment, budget, all hyperparameters and learning rates, seeds, evaluation protocol and metric definitions. Only random variation should differ.
- **Code:** written independently. Hyperparameters are in `train.py` rather than in YAML files, and there are no files from the aaareeev repo (no env_wrapper/utils/test_env and no shipped models).
- **Runs:** 33 instead of 37, because SAC lr_high and TD3 lr_low have no extra seeds 3-4 here. So "tuned" results in this version use 3 seeds, unlike RL_project's 5.
- **Job order and devices:** the launcher queues SAC, TD3, then PPO (RL_project used PPO, SAC, TD3). Correction: an earlier draft of this file said some runs would train on a different device. A check on 2026-12-25 showed **every v2 run used the same device (GPU or CPU) as its RL_project counterpart**, because the GPU/CPU alternation is computed over the SAC/TD3 jobs in the same relative order in both launchers.
- **Plots:** `plot.py` makes the main curves, the sweep figure and the table. The RL_project extras (training-return plot, bar chart, before/after-tuning plot) will be made separately for v2 if needed.

## Provenance: what in v2 is or is not influenced by the aaareeev repo
Timeline (UTC+4): the person shared the aaareeev repo link on 2026-12-19 at 14:26, and Claude read its files right after that (README, train.py, configs, evaluate.py, plot_results.py, env_wrapper.py, utils.py, requirements.txt).

| Commit | Time | What | Before/after seeing the repo | Influence |
|---|---|---|---|---|
| f3a4375 | 12-19 14:06 | train.py, run_all.py, plot.py, README | before | none |
| f956ae2 | 12-19 14:15 | watch.py (live viewer) | before | none |
| 0dce118 | 12-19 14:32 | 50k-step checkpoints with resume; SAC/TD3 GPU/CPU split | **after** | **The idea of checkpointing, and the 50k interval, came from the repo** (its train.py uses SB3 `CheckpointCallback(save_freq=50_000)`). Our implementation is different and our own: a custom callback that keeps only the latest checkpoint, saves the replay buffer and normalisation stats, and resumes training automatically. The GPU/CPU split is our own (from our speed tests). |
| 4a06247 | 12-19 14:33 | notes/baseline_reference.md | after | A text summary of the repo's setup and reported numbers, for the report's related-work part. Not code. |
| fc740b1 | 12-25 14:52 | Monitor episode logging (`monitor_dir` in make_vec_env); status.py | after | Episode logging uses SB3's standard Monitor wrapper. The repo also logs with Monitor, but this is a standard SB3 feature, and we added it so status.py can show speed and ETA. status.py was first written by Claude for the RL_project version and contains no repo code. |
| (uncommitted) | 12-25 | report_outputs.py (tables and projector plots) | after | none; our own analysis script |

Not from the repo: all hyperparameters (the RL Baselines3 Zoo values and SB3 defaults; the repo used plain SB3 defaults), multi-seed runs, the learning-rate sweep, periodic evaluation, PPO normalisation, the mean ± std analysis, and the parallel launcher.

**Automated check:** every v2 .py file was compared with every .py file of the original repo (commit c79d0bd), using difflib similarity plus shared non-trivial lines (over 25 characters, ignoring imports and comments). The highest whole-file similarity was 0.04. The only shared lines were `if __name__ == "__main__":` and `action = env.action_space.sample()`, which are standard boilerplate. No file or function was copied.

## Verification of this file's settings (2026-12-25, during training)
- Learning rates were read from each run's `logs/runs/<run>/config.json` (the `hparams` saved at launch): PPO base 2.0633e-05; SAC 1e-4 / 3e-4 / 9e-4; TD3 3.333e-4 / 1e-3 (TD3 lr_high and the PPO sweep had not started yet, and use the same ×3 and ÷3 rule in code).
- All other hyperparameters were read back from saved checkpoint models (`ckpt/model.zip` of the seed-1 base runs) and match the lists above: PPO n_steps 512, batch 64, 20 epochs, gamma 0.98, GAE 0.92, clip 0.1, ent 0.000401762, vf 0.58096, grad-norm 0.8, policy_kwargs as listed, VecNormalize obs+reward, clip 10/10, gamma 0.98, eps 1e-8. SAC buffer 1e6, batch 256, learning_starts 10k, tau 0.005, 1 gradient step per env step, ent_coef auto, target entropy -6, 2 critics, actor 256-256. TD3 same buffer/batch/tau/start, policy delay 2, target noise 0.2 (clip 0.5), action noise N(0, 0.1), 2 critics, actor 400-300. n_envs = 1 for all.
- Std type: population std (ddof = 0) in all tables and plots. `final_std_v2.md` lists the sample std too.
- Table layouts match facts.md: `per_seed_v2.md` uses the same columns (Run, Seed, Device, Final, Best, AUC, Steps to 5,000, Steps to 8,000, Wall-clock), and `final_std_v2.md` matches the summary table.

## Verification that v2 results come from today's v2 runs (2026-12-25, about 20:45)
- All v2 run files (config.json, evaluations.npz, final_model.zip, TensorBoard events) have modification times between 2026-12-25 14:52 and 20:40. No file in `logs/runs` is older than 14:50 today. TensorBoard event file names contain today's Unix time and the v2 process IDs.
- No v2 run was resumed from a checkpoint (no "[resume]" in any stdout.txt). The old partial logs from Dec 19 were moved to `logs/old_attempts/` before launch, so nothing could be resumed from them.
- No v2 script contains a path to RL_project or any parent directory. All paths are relative to the v2 folder. The running training processes have `/home/isaac/RL_project_old_backup` as their working directory.
- The files are separate (different inodes). Example: `sac_base_s1/evaluations.npz` is **byte-identical** to RL_project's, while `final_model.zip` differs in its header bytes (timestamps in the zip). The wall-clock times also differ slightly between the versions (for example sac_base_s0 took 5.74 h in v2 vs 5.70 h in v1).
- **Why the returns are identical:** the same seeds, hyperparameters, library versions, hardware and device per run make SB3 + MuJoCo training deterministic here, so the v2 runs reproduced the v1 trajectories exactly. This is a reproducibility result, not a copy.
