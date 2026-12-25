"""Open the HalfCheetah simulation window and watch an agent.

    python watch.py                          # random actions (no training needed)
    python watch.py --run sac_base_s0        # trained agent from logs/runs/sac_base_s0

A run can be watched once its final_model.zip exists (when the run has finished).
"""
import argparse
import pickle
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3 import PPO, SAC, TD3

p = argparse.ArgumentParser()
p.add_argument("--run", default=None, help="folder name under logs/runs, e.g. sac_base_s0")
p.add_argument("--episodes", type=int, default=3)
p.add_argument("--logdir", default="logs/runs")
p.add_argument("--render-mode", default="human", help=argparse.SUPPRESS)  # rgb_array for tests
args = p.parse_args()


def make_viewer_env(render_mode="human"):
    """HalfCheetah with a camera that follows the robot and a longer floor.

    Viewing only: the standard floor ends at x = 40 m, which a good agent passes in
    about 10 s, and the default camera stays still. Physics are otherwise unchanged.
    """
    src = Path(gym.__file__).parent / "envs/mujoco/assets/half_cheetah.xml"
    xml = Path(__file__).resolve().parent / "viewer_assets" / "half_cheetah_long_floor.xml"
    if not xml.exists():
        xml.parent.mkdir(exist_ok=True)
        xml.write_text(src.read_text()
                       .replace('size="40 40 40" type="plane"', 'size="2000 40 40" type="plane"')
                       .replace('texrepeat="60 60"', 'texrepeat="3000 60"'))
    camera = {"type": mujoco.mjtCamera.mjCAMERA_TRACKING, "trackbodyid": 1,
              "distance": 5.0, "elevation": -15.0, "azimuth": 90.0, "lookat": [0.0, 0.0, 0.5]}
    return gym.make("HalfCheetah-v5", render_mode=render_mode, width=1280, height=720,
                    xml_file=str(xml), default_camera_config=camera)


env = make_viewer_env(args.render_mode)  # live window only, nothing is saved
if args.render_mode == "human":
    env.reset(seed=0)
    env.render()
    env.unwrapped.mujoco_renderer.viewer._hide_menu = True  # hide the help overlay

model, obs_rms = None, None
if args.run:
    run = Path(args.logdir) / args.run
    if not (run / "final_model.zip").exists():
        raise SystemExit(f"{run}/final_model.zip not found yet: that run has not finished.")
    algo = {"ppo": PPO, "sac": SAC, "td3": TD3}[args.run.split("_")[0]]
    model = algo.load(run / "final_model", device="cpu")
    if (run / "vecnormalize.pkl").exists():  # PPO normalizes observations
        with open(run / "vecnormalize.pkl", "rb") as f:
            vn = pickle.load(f)
        obs_rms, clip, eps = vn.obs_rms, vn.clip_obs, vn.epsilon

for ep in range(args.episodes):
    obs, _ = env.reset(seed=ep)
    total, done = 0.0, False
    while not done:
        if model is None:
            action = env.action_space.sample()
        else:
            o = obs if obs_rms is None else np.clip(
                (obs - obs_rms.mean) / np.sqrt(obs_rms.var + eps), -clip, clip)
            action, _ = model.predict(o, deterministic=True)
        obs, r, term, trunc, _ = env.step(action)
        total += r
        done = term or trunc
    print(f"episode {ep}: return {total:.0f}")
env.close()
