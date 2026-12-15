# Simulate a pendulum in MuJoCo, log its state, and plot it with subplots.
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "site" / "img" / "ch01" / "pendulum.png"

XML = """
<mujoco>
  <worldbody>
    <body name="arm">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.02" mass="0.5"/>
      <site name="tip" pos="0.5 0 0"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

times, angles, speeds, tips = [], [], [], []
for step in range(2000):                       # 2000 steps x 0.002 s = 4 s
    mujoco.mj_step(model, data)
    times.append(data.time)
    angles.append(data.qpos[0])               # a single element: a plain number, safe to store
    speeds.append(data.qvel[0])
    tips.append(data.site("tip").xpos.copy())  # an array: COPY it (lesson 1.3)
tips = np.array(tips)                          # list of 3-vectors -> array of shape (N, 3)

fig, axes = plt.subplots(2, 2, figsize=(8, 5.5))
axes[0, 0].plot(times, np.degrees(angles))
axes[0, 0].set(xlabel="time (s)", ylabel="angle (deg)", title="Joint angle")
axes[1, 0].plot(times, speeds, color="tab:orange")
axes[1, 0].set(xlabel="time (s)", ylabel="angular velocity (rad/s)", title="Joint velocity")
axes[0, 1].plot(tips[:, 0], tips[:, 2], color="tab:green")
axes[0, 1].set(xlabel="x (m)", ylabel="z (m)", title="Tip path (side view)", aspect="equal")
axes[1, 1].plot(np.degrees(angles), speeds, color="tab:purple")
axes[1, 1].set(xlabel="angle (deg)", ylabel="velocity (rad/s)", title="Phase portrait")
for ax in axes.flat:
    ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT, dpi=110)
print(f"logged {len(times)} steps, final angle {np.degrees(angles[-1]):.1f} deg; saved {OUT.name}")
