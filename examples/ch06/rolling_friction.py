"""condim 3, 4 and 6: sliding, torsional and rolling friction on a ball."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

XML = """
<mujoco>
  <option cone="elliptic"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" condim="{condim}" friction="1 {torsion} {rolling}"/>
    <body name="ball" pos="0 0 0.05">
      <freejoint/>
      <geom type="sphere" size="0.05" mass="0.2" condim="{condim}" friction="1 {torsion} {rolling}"/>
    </body>
  </worldbody>
</mujoco>
"""


def run(condim, torsion, rolling, qvel):
    model = mujoco.MjModel.from_xml_string(XML.format(condim=condim, torsion=torsion, rolling=rolling))
    data = mujoco.MjData(model)
    data.qvel[:] = qvel
    log = []
    for _ in range(1500):                                   # 3 s
        mujoco.mj_step(model, data)
        log.append((data.time, data.qvel[0], data.qvel[5]))
    return np.array(log), data.contact[0].dim


rolling_start = [1.0, 0, 0, 0, 1.0 / 0.05, 0]             # 1 m/s, rolling without slipping
spinning_start = [0, 0, 0, 0, 0, 20.0]                     # spinning in place at 20 rad/s
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for condim, rolling, color, style in [(3, 0.005, "#ec4647", "--"), (6, 0.0001, "#f47230", "-"),
                                     (6, 0.005, "#257de0", "-")]:
    log, dim = run(condim, 0.005, rolling, rolling_start)
    print(f"rolling: condim={condim} (contact dim {dim}), rolling friction {rolling}: "
          f"speed after 3 s = {log[-1, 1]:.3f} m/s")
    ax.plot(log[:, 0], log[:, 1], color=color, lw=2, label=f"condim {condim}, rolling μ = {rolling}")
for condim in [3, 4]:
    log, dim = run(condim, 0.005, 0.0001, spinning_start)
    print(f"spinning: condim={condim}: spin after 3 s = {log[-1, 2]:.2f} rad/s")

ax.set_xlabel("time [s]")
ax.set_ylabel("ball speed [m/s]")
ax.grid(color="#e7e7e7")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(Path(__file__).parents[2] / "site" / "img" / "ch06" / "rolling_friction.png", dpi=110)
