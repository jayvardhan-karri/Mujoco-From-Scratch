from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
IMG = HERE.parents[1] / "site" / "img" / "ch03"

model = mujoco.MjModel.from_xml_path(str(HERE / "pendulum.xml"))  # has <flag energy="enable"/>
data = mujoco.MjData(model)
data.qpos[0] = 1.0                                   # start 1 rad (57 degrees) from vertical

n_steps = round(4.0 / model.opt.timestep)
log = np.zeros((n_steps, 3))                         # columns: time, potential, kinetic

for i in range(n_steps):
    mujoco.mj_step(model, data)
    log[i] = [data.time, data.energy[0], data.energy[1]]

t, potential, kinetic = log[:, 0], log[:, 1], log[:, 2]
total = potential + kinetic
print(f"total energy: start {total[0]:.4f} J, end {total[-1]:.4f} J, "
      f"max-min {total.max() - total.min():.4f} J")

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(t, potential, color="#257de0", linewidth=2, label="potential")
ax.plot(t, kinetic, color="#f47230", linewidth=2, label="kinetic")
ax.plot(t, total, color="#191919", linewidth=2, label="total")
ax.set_xlabel("time [s]")
ax.set_ylabel("energy [J]")
ax.set_title("Pendulum energy (data.energy)")
ax.set_ylim(-0.5, 13.5)
ax.legend(loc="upper center", ncol=3)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(IMG / "pendulum_energy.png", dpi=110)
print("saved pendulum_energy.png")
