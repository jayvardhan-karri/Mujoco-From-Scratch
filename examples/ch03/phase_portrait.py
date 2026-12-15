from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
IMG = HERE.parents[1] / "site" / "img" / "ch03"

model = mujoco.MjModel.from_xml_path(str(HERE / "pendulum.xml"))
data = mujoco.MjData(model)
n_steps = round(6.0 / model.opt.timestep)

fig, ax = plt.subplots(figsize=(5, 4))
colors = ["#257de0", "#f47230", "#00b894"]
for start_angle, color in zip([0.5, 1.5, 2.8], colors):
    mujoco.mj_resetData(model, data)
    data.qpos[0] = start_angle
    angle = np.zeros(n_steps)
    speed = np.zeros(n_steps)
    for i in range(n_steps):
        mujoco.mj_step(model, data)
        angle[i] = data.qpos[0]
        speed[i] = data.qvel[0]
    print(f"start {start_angle} rad: max speed {np.abs(speed).max():.2f} rad/s")
    ax.plot(angle, speed, color=color, linewidth=2, label=f"start at {start_angle} rad")

ax.set_xlabel("angle qpos [rad]")
ax.set_ylabel("angular velocity qvel [rad/s]")
ax.set_title("Pendulum phase portrait")
ax.set_ylim(-7.5, 9.5)
ax.legend(loc="upper center", ncol=3, fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(IMG / "pendulum_phase.png", dpi=110)
print("saved pendulum_phase.png")
