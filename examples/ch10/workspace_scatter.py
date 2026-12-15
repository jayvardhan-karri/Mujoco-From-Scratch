"""Sample random joint angles, run FK, and plot every end-effector position: the workspace."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda()
rng = np.random.default_rng(seed=0)
lo, hi = model.jnt_range[:7, 0], model.jnt_range[:7, 1]     # arm joint limits

N = 5000
points = np.zeros((N, 3))
for k in range(N):
    data.qpos[:7] = rng.uniform(lo, hi)        # random angles inside the limits
    mujoco.mj_kinematics(model, data)          # FK only: fast, no dynamics
    points[k] = data.site("ee").xpos

print(f"{N} samples, x in [{points[:, 0].min():.2f}, {points[:, 0].max():.2f}] m")
print(f"max distance from joint2 axis: "
      f"{np.linalg.norm(points - [0, 0, 0.333], axis=1).max():.3f} m")
print(f"{(points[:, 2] < 0).mean() * 100:.1f} % of samples are below the floor (z < 0)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.6))
ax1.scatter(points[:, 0], points[:, 1], s=1, c=points[:, 2], cmap="viridis")
ax1.set(title="top view", xlabel="x (m)", ylabel="y (m)", aspect="equal")
sc = ax2.scatter(points[:, 0], points[:, 2], s=1, c=points[:, 2], cmap="viridis")
ax2.axhline(0, color="k", lw=0.8)
ax2.set(title="side view", xlabel="x (m)", ylabel="z (m)", aspect="equal")
fig.colorbar(sc, ax=ax2, label="z (m)")
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parents[2] / "site/img/ch10/workspace.png", dpi=110)
