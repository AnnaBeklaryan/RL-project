"""Record one presentation video (MP4) of a trained agent, offscreen (no window).

    python record_video.py --run ppo_base_s1
    python record_video.py --run sac_base_s2 --episode-seed 1000

One full episode (1,000 steps = 50 s of simulated time at 20 fps), a camera that follows
the cheetah, the algorithm name and the running/final return drawn on each frame.
Writes videos_v2/<run>_v2.mp4 and a still frame videos_v2/<run>_v2.png.
Needs the ffmpeg command-line tool.
"""
import argparse
import pickle
import subprocess
from pathlib import Path

import cv2
import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3 import PPO, SAC, TD3

ROOT = Path(__file__).resolve().parent
ALGOS = {"ppo": PPO, "sac": SAC, "td3": TD3}
NAMES = {"ppo": "PPO", "sac": "SAC", "td3": "TD3"}
W, H = 1280, 720

p = argparse.ArgumentParser()
p.add_argument("--run", required=True, help="folder in logs/runs, e.g. ppo_base_s1")
p.add_argument("--episode-seed", type=int, default=1000)
p.add_argument("--still-step", type=int, default=600, help="step used for the PNG still")
args = p.parse_args()

run = ROOT / "logs" / "runs" / args.run
algo = args.run.split("_")[0]
model = ALGOS[algo].load(run / "final_model", device="cpu")
norm = lambda o: o
if (run / "vecnormalize.pkl").exists():  # PPO: same observation normalisation as in training
    vn = pickle.load(open(run / "vecnormalize.pkl", "rb"))
    norm = lambda o: np.clip((o - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon),
                             -vn.clip_obs, vn.clip_obs)

# Viewing-only model copy with a longer floor (the standard floor ends at x = 40 m).
src = Path(gym.__file__).parent / "envs/mujoco/assets/half_cheetah.xml"
xml = ROOT / "viewer_assets" / "half_cheetah_long_floor.xml"
if not xml.exists():
    xml.parent.mkdir(exist_ok=True)
    xml.write_text(src.read_text()
                   .replace('size="40 40 40" type="plane"', 'size="2000 40 40" type="plane"')
                   .replace('texrepeat="60 60"', 'texrepeat="3000 60"'))
env = gym.make("HalfCheetah-v5", xml_file=str(xml))
m, d = env.unwrapped.model, env.unwrapped.data
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
renderer = mujoco.Renderer(m, H, W)
cam = mujoco.MjvCamera()
cam.type, cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, 1
cam.distance, cam.elevation, cam.azimuth = 5.0, -15.0, 90.0

out = ROOT / "videos_v2"
out.mkdir(exist_ok=True)
mp4 = out / f"{args.run}_v2.mp4"
fps = round(1 / env.unwrapped.dt)  # 20 steps per simulated second -> real time
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                       "-pix_fmt", "yuv420p", "-crf", "20", str(mp4)], stdin=subprocess.PIPE)


def label(frame, lines):
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    for i, (text, scale) in enumerate(lines):
        y = 55 + i * 50
        cv2.putText(img, text, (30, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(img, text, (30, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# First pass: play the episode to get the real final return (deterministic policy).
def play():
    obs, _ = env.reset(seed=args.episode_seed)
    total, frames_needed = 0.0, []
    for t in range(1000):
        action, _ = model.predict(norm(obs), deterministic=True)
        obs, r, term, trunc, _ = env.step(action)
        total += r
        yield t, total
        if term or trunc:
            break


final = 0.0
for _, final in play():
    pass

still = None
for t, total in play():  # same seed + deterministic policy -> identical episode
    cam.lookat[:] = d.xpos[1]
    renderer.update_scene(d, camera=cam)
    frame = label(renderer.render(), [
        (f"{NAMES[algo]}  ({args.run}, trained 1M steps)", 1.1),
        (f"return so far: {total:7.0f}   episode return: {final:.0f}", 0.9),
        (f"step {t + 1}/1000   speed {d.qvel[0]:4.1f} m/s", 0.9)])
    ff.stdin.write(frame.tobytes())
    if t == args.still_step:
        still = frame
ff.stdin.close()
ff.wait()
cv2.imwrite(str(out / f"{args.run}_v2.png"), cv2.cvtColor(still, cv2.COLOR_RGB2BGR))
print(f"{mp4}  episode return {final:.0f}")
