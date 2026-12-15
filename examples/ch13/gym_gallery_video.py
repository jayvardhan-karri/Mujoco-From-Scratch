"""Lesson 13.2: render Gymnasium MuJoCo envs offscreen: a picture gallery and a short video."""
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "site" / "img" / "ch13"
OUT.mkdir(parents=True, exist_ok=True)

# 1) one frame of eight environments, after a few random steps
tiles = []
for env_id in ["InvertedPendulum-v5", "InvertedDoublePendulum-v5", "Reacher-v5", "Pusher-v5",
               "Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"]:
    env = gym.make(env_id, render_mode="rgb_array", width=240, height=180)
    env.reset(seed=0)
    env.action_space.seed(0)
    for _ in range(5):
        env.step(env.action_space.sample())
    tiles.append(env.render())                     # (180, 240, 3) uint8 image
    env.close()
grid = np.vstack([np.hstack(tiles[0:4]), np.hstack(tiles[4:8])])
imageio.imwrite(OUT / "gym_gallery.png", grid)
print("gallery:", grid.shape)

# 2) a random-policy video of Ant-v5 (resetting whenever an episode ends)
env = gym.make("Ant-v5", render_mode="rgb_array", width=480, height=352)
env.reset(seed=1)
env.action_space.seed(1)
frames = []
for _ in range(150):                               # 150 steps x 0.05 s = 7.5 s
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    frames.append(env.render())
    if terminated or truncated:
        env.reset()
env.close()
fps = round(1 / env.unwrapped.dt)                  # 20 fps = real time
imageio.mimsave(OUT / "ant_random.mp4", frames, fps=fps, quality=6)
print(f"video: {len(frames)} frames at {fps} fps")
