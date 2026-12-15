"""Chapter 5 quiz solution: PD + gravity compensation for the two-link arm."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
model = mujoco.MjModel.from_xml_path(str(HERE / "two_link_arm.xml"))
data = mujoco.MjData(model)

TARGET = np.array([np.radians(45), np.radians(-60)])    # shoulder, elbow
KP = np.array([60.0, 30.0])
KD = np.array([6.0, 2.0])

log = []
while data.time < 3.0:
    error = TARGET - data.qpos
    data.ctrl[:] = KP * error - KD * data.qvel + data.qfrc_bias   # PD + gravity/Coriolis
    mujoco.mj_step(model, data)
    log.append((data.time, *data.qpos))
log = np.array(log)

for j, name in enumerate(["shoulder", "elbow"]):
    q = log[:, 1 + j]
    overshoot = max(0.0, np.max(np.sign(TARGET[j]) * (q - TARGET[j])))
    outside = np.nonzero(np.abs(q - TARGET[j]) > 0.02 * abs(TARGET[j]))[0]
    print(f"{name:8s}: final {np.degrees(q[-1]):6.2f} deg (target {np.degrees(TARGET[j]):5.1f}),"
          f" overshoot {np.degrees(overshoot):4.2f} deg, settled after {log[outside[-1], 0]:.2f} s")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
for j, (name, color) in enumerate([("shoulder", "#257de0"), ("elbow", "#f47230")]):
    ax.plot(log[:, 0], np.degrees(log[:, 1 + j]), color=color, lw=2, label=name)
    ax.axhline(np.degrees(TARGET[j]), color=color, ls="--", lw=1)
ax.set_xlabel("time [s]")
ax.set_ylabel("joint angle [deg]")
ax.grid(color="#e7e7e7")
ax.legend()
fig.tight_layout()
fig.savefig(HERE.parents[1] / "site" / "img" / "ch05" / "ex_two_link_pd.png", dpi=110)
