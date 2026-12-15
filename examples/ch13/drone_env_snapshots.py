"""Lesson 13.3: four random initial states of the hover env (domain randomization in action)."""
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from drone_hover_env import DroneHoverEnv

OUT = Path(__file__).resolve().parents[2] / "site" / "img" / "ch13"
env = DroneHoverEnv(render_mode="rgb_array", width=320, height=240)
tiles = []
for seed in range(4):
    obs, _ = env.reset(seed=seed)
    mass = env.model.body_mass[env.body_id]
    print(f"seed {seed}: start {np.round(env.data.qpos[:3], 2)}, "
          f"distance {np.linalg.norm(obs[:3]):.2f} m, mass {mass:.3f} kg")
    tiles.append(env.render())
env.close()
imageio.imwrite(OUT / "drone_env_resets.png", np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
print("saved drone_env_resets.png")
