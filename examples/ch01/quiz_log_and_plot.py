# Chapter 1 quiz: drop a ball on a floor, log position and velocity, plot both.
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "site" / "img" / "ch01" / "quiz_drop.png"

XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

times, positions, velocities = [], [], []
for _ in range(500):                          # 1 s
    mujoco.mj_step(model, data)
    times.append(data.time)
    positions.append(data.qpos[0:3].copy())   # copy: qpos[0:3] is a view!
    velocities.append(data.qvel[0:3].copy())
positions = np.array(positions)               # shape (500, 3)
velocities = np.array(velocities)

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6, 5))
axes[0].plot(times, positions[:, 2])
axes[0].axhline(0.1, color="gray", linestyle="--", label="radius (touching)")
axes[0].set(ylabel="height z (m)", title="Ball dropped on a floor")
axes[0].legend()
axes[1].plot(times, velocities[:, 2], color="tab:orange")
axes[1].set(xlabel="time (s)", ylabel="vertical velocity (m/s)")
for ax in axes:
    ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT, dpi=110)
print(f"positions {positions.shape}, lowest z = {positions[:, 2].min():.4f} m, "
      f"fastest fall = {velocities[:, 2].min():.3f} m/s; saved {OUT.name}")
