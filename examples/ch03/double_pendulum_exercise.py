from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
IMG = HERE.parents[1] / "site" / "img" / "ch03"

model = mujoco.MjModel.from_xml_path(str(HERE / "double_pendulum.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("bent").id)

shoulder_adr = model.joint("shoulder").qposadr[0]
elbow_adr = model.joint("elbow").qposadr[0]

n_steps = round(10.0 / model.opt.timestep)        # 10 s
log = np.zeros((n_steps, 3))                      # time, shoulder, elbow
for i in range(n_steps):
    mujoco.mj_step(model, data)
    log[i] = [data.time, data.qpos[shoulder_adr], data.qpos[elbow_adr]]

print("logged", log.shape[0], "rows; final angles", log[-1, 1:].round(3), "rad")

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(log[:, 0], log[:, 1], color="#257de0", linewidth=1.5, label="shoulder")
ax.plot(log[:, 0], log[:, 2], color="#f47230", linewidth=1.5, label="elbow")
ax.set_xlabel("time [s]")
ax.set_ylabel("joint angle [rad]")
ax.set_title("Double pendulum from keyframe 'bent'")
ax.legend(loc="lower left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(IMG / "double_pendulum_angles.png", dpi=110)
print("saved double_pendulum_angles.png")
