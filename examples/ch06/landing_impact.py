"""Drop a small drone on its landing gear and measure the impact force."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
TEMPLATE = (HERE / "landing_drone.xml").read_text()


def drop(foot_solref):
    model = mujoco.MjModel.from_xml_string(TEMPLATE.replace("{foot_solref}", foot_solref))
    data = mujoco.MjData(model)
    floor = model.geom("floor").id
    weight = model.body("drone").subtreemass[0] * 9.81
    f6, log = np.zeros(6), []
    while data.time < 1.2:
        mujoco.mj_step(model, data)
        ground = 0.0                                         # total normal force from the floor
        for i, c in enumerate(data.contact[:data.ncon]):
            if floor in c.geom:
                mujoco.mj_contactForce(model, data, i, f6)
                ground += f6[0]                              # f6[0] = normal component
        log.append((data.time, ground, data.sensordata.sum()))
    return np.array(log), weight


fig, ax = plt.subplots(figsize=(6.4, 3.6))
for solref, label, color in [("0.02 1", "default feet", "#257de0"),
                             ("0.2 1", "soft feet (solref 0.2 1)", "#f47230")]:
    log, weight = drop(solref)
    peak = log[:, 1].max()
    print(f"{label:26s} peak {peak:6.1f} N = {peak / weight:4.1f} x weight;"
          f" final {log[-1, 1]:.2f} N (weight {weight:.2f} N); touch sensors {log[-1, 2]:.2f} N")
    ax.plot(log[:, 0], log[:, 1] / weight, color=color, lw=2, label=label)
ax.set_xlim(0.2, 1.2)
ax.set_xlabel("time [s]")
ax.set_ylabel("ground force / weight")
ax.grid(color="#e7e7e7")
ax.legend()
fig.tight_layout()
fig.savefig(HERE.parents[1] / "site" / "img" / "ch06" / "landing_impact.png", dpi=110)
