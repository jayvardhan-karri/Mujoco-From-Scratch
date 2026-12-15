"""Energy conservation of an undamped pendulum under each integrator."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

XML = """
<mujoco>
  <option timestep="0.01" integrator="{integrator}">
    <flag energy="enable"/>          <!-- ask MuJoCo to fill data.energy -->
  </option>
  <worldbody>
    <body name="pole" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.015" mass="0.1"/>
      <geom type="sphere" pos="0 0 -0.5" size="0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""
fig, ax = plt.subplots(figsize=(6.4, 3.8))
styles = {"Euler": ("#ec4647", "-", 4), "implicit": ("#f47230", "--", 2.5),
          "implicitfast": ("#00b894", ":", 1.5), "RK4": ("#257de0", "-", 2)}
for integrator, (color, style, width) in styles.items():
    model = mujoco.MjModel.from_xml_string(XML.format(integrator=integrator))
    data = mujoco.MjData(model)
    data.qpos[0] = np.pi / 2                       # start horizontal, at rest
    mujoco.mj_forward(model, data)
    e0 = data.energy.sum()                         # potential + kinetic
    t, err = [], []
    while data.time < 20.0:
        mujoco.mj_step(model, data)
        t.append(data.time)
        err.append(1000 * (data.energy.sum() - e0))      # error in millijoules
    print(f"{integrator:12s}: energy error after 20 s = {err[-1]:+9.4f} mJ,"
          f" largest |error| = {np.abs(err).max():8.4f} mJ")
    ax.plot(t, err, color=color, ls=style, lw=width, label=integrator)
ax.set_xlabel("time [s]")
ax.set_ylabel("energy error [mJ]")
ax.grid(color="#e7e7e7")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(Path(__file__).parents[2] / "site" / "img" / "ch06" / "energy_drift.png", dpi=110)
