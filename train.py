"""Train one PPO / SAC / TD3 agent on HalfCheetah-v5.

Example:
    python train.py --algo sac --seed 0 --timesteps 1000000
    python train.py --algo ppo --seed 1 --variant lr_high

Each run writes to logs/runs/<algo>_<variant>_s<seed>/:
    tb/                TensorBoard event files (training stats + eval/mean_reward)
    evaluations.npz    periodic deterministic evaluation (used by plot.py)
    config.json        exact hyperparameters
    ckpt/              latest checkpoint (every 50k steps); rerunning resumes from it
    final_model.zip    trained policy
    done.txt           written only when the run finished
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import VecNormalize

ENV_ID = "HalfCheetah-v5"

# Base configs: RL Baselines3 Zoo tuned values for HalfCheetah.
BASE = {
    "ppo": dict(
        normalize=True, n_envs=1, n_steps=512, batch_size=64, gamma=0.98,
        learning_rate=2.0633e-05, ent_coef=0.000401762, clip_range=0.1,
        n_epochs=20, gae_lambda=0.92, max_grad_norm=0.8, vf_coef=0.58096,
        policy_kwargs=dict(log_std_init=-2, ortho_init=False, activation_fn="relu",
                           net_arch=dict(pi=[256, 256], vf=[256, 256])),
    ),
    "sac": dict(normalize=False, n_envs=1, learning_starts=10000, learning_rate=3e-4,
                batch_size=256, buffer_size=1_000_000, gamma=0.99, tau=0.005),
    "td3": dict(normalize=False, n_envs=1, learning_starts=10000, learning_rate=1e-3,
                batch_size=256, buffer_size=1_000_000, gamma=0.99, tau=0.005,
                noise_std=0.1),
}

# Small hyperparameter sweep: learning rate x0.33 and x3 around the base value.
VARIANTS = {
    "base": {},
    "lr_low": {"lr_scale": 1 / 3},
    "lr_high": {"lr_scale": 3.0},
}

class Checkpoint(BaseCallback):
    """Every `freq` steps save model, replay buffer and normalization stats to out/ckpt.

    Written to a temp folder first and then renamed, so a crash mid-save never
    leaves a broken checkpoint. Only the latest checkpoint is kept.
    """

    def __init__(self, path, freq):
        super().__init__()
        self.path, self.freq = Path(path), freq

    def _on_step(self):
        if self.num_timesteps % self.freq == 0:
            tmp = self.path.with_name("ckpt_tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir()
            self.model.save(tmp / "model")
            if getattr(self.model, "replay_buffer", None) is not None:
                self.model.save_replay_buffer(tmp / "replay.pkl")
            if isinstance(self.model.get_env(), VecNormalize):
                self.model.get_env().save(str(tmp / "vecnorm.pkl"))
            (tmp / "step.txt").write_text(str(self.num_timesteps))
            shutil.rmtree(self.path, ignore_errors=True)
            tmp.rename(self.path)
        return True


ALGOS = {"ppo": PPO, "sac": SAC, "td3": TD3}
ACTS = {"relu": torch.nn.ReLU, "tanh": torch.nn.Tanh}


def build_config(algo, variant):
    cfg = json.loads(json.dumps(BASE[algo]))  # deep copy
    v = VARIANTS[variant]
    if "lr_scale" in v:
        cfg["learning_rate"] *= v["lr_scale"]
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", choices=VARIANTS, default="base")
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--ckpt-freq", type=int, default=50_000)
    p.add_argument("--device", default="auto", help="auto: cuda for SAC/TD3, cpu for PPO")
    p.add_argument("--logdir", default="logs/runs")
    args = p.parse_args()

    torch.set_num_threads(1)
    device = args.device
    if device == "auto":
        device = "cpu" if args.algo == "ppo" else ("cuda" if torch.cuda.is_available() else "cpu")

    name = f"{args.algo}_{args.variant}_s{args.seed}"
    out = Path(args.logdir) / name
    out.mkdir(parents=True, exist_ok=True)
    cfg = build_config(args.algo, args.variant)
    with open(out / "config.json", "w") as f:
        json.dump({**vars(args), "device": device, "env": ENV_ID, "hparams": cfg}, f, indent=2)

    normalize = cfg.pop("normalize")
    n_envs = cfg.pop("n_envs")
    resume = (out / "ckpt" / "step.txt").exists()
    env = make_vec_env(ENV_ID, n_envs=n_envs, seed=args.seed, monitor_dir=str(out),
                       monitor_kwargs={"override_existing": not resume})
    eval_env = make_vec_env(ENV_ID, n_envs=1, seed=args.seed + 10_000)
    if normalize:
        env = VecNormalize(env, gamma=cfg["gamma"])
        eval_env = VecNormalize(eval_env, training=False, norm_reward=False)

    if "policy_kwargs" in cfg and "activation_fn" in cfg["policy_kwargs"]:
        cfg["policy_kwargs"]["activation_fn"] = ACTS[cfg["policy_kwargs"]["activation_fn"]]
    if args.algo == "td3":
        std = cfg.pop("noise_std")
        n_act = env.action_space.shape[0]
        cfg["action_noise"] = NormalActionNoise(np.zeros(n_act), std * np.ones(n_act))

    ckpt = out / "ckpt"
    eval_cb = EvalCallback(eval_env, eval_freq=max(args.eval_freq // n_envs, 1),
                           n_eval_episodes=args.eval_episodes, log_path=str(out),
                           best_model_save_path=None, deterministic=True, verbose=0)
    if (ckpt / "step.txt").exists():  # resume from the last checkpoint
        if normalize:
            env = VecNormalize.load(str(ckpt / "vecnorm.pkl"), env.venv)
        model = ALGOS[args.algo].load(ckpt / "model", env=env, device=device,
                                      tensorboard_log=str(out / "tb"))
        if (ckpt / "replay.pkl").exists():
            model.load_replay_buffer(ckpt / "replay.pkl")
        start = model.num_timesteps
        if (out / "evaluations.npz").exists():  # keep eval history up to the checkpoint
            ev = np.load(out / "evaluations.npz")
            keep = ev["timesteps"] <= start
            eval_cb.evaluations_timesteps = list(ev["timesteps"][keep])
            eval_cb.evaluations_results = [list(r) for r in ev["results"][keep]]
            eval_cb.evaluations_length = [list(r) for r in ev["ep_lengths"][keep]]
        print(f"[resume] {name} from step {start}", flush=True)
    else:
        model = ALGOS[args.algo]("MlpPolicy", env, seed=args.seed, device=device,
                                 tensorboard_log=str(out / "tb"), verbose=0, **cfg)
        start = 0

    t0 = time.time()
    model.learn(total_timesteps=args.timesteps - start, reset_num_timesteps=start == 0,
                callback=[eval_cb, Checkpoint(ckpt, args.ckpt_freq)], tb_log_name=name,
                progress_bar=False)
    elapsed = time.time() - t0
    model.save(out / "final_model")
    if normalize:
        env.save(str(out / "vecnormalize.pkl"))
    shutil.rmtree(ckpt, ignore_errors=True)  # final model replaces the checkpoint
    (out / "done.txt").write_text(f"{elapsed:.0f} s, {(args.timesteps - start) / elapsed:.0f} steps/s\n")
    print(f"[done] {name}: {elapsed / 60:.1f} min, last eval "
          f"{eval_cb.last_mean_reward:.1f}", flush=True)

if __name__ == "__main__":
    main()
