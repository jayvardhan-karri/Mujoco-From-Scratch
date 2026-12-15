"""Motor dynamics as a first-order lag: dyntype filter vs filterexact."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle  # only sets colours/fonts for the figure

XML = """
<mujoco>
  <option gravity="0 0 0" timestep="{dt}"/>
  <worldbody>
    <body>
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.02" mass="1"/>
      <site name="rotor"/>
    </body>
  </worldbody>
  <actuator>
    <general name="filter"      site="rotor" gear="0 0 1 0 0 0" dyntype="filter"      dynprm="0.02"/>
    <general name="filterexact" site="rotor" gear="0 0 1 0 0 0" dyntype="filterexact" dynprm="0.02"/>
  </actuator>
</mujoco>
"""
tau = 0.02  # motor time constant [s]
plotstyle.use()
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, dt in zip(axes, [0.002, 0.03]):
    model = mujoco.MjModel.from_xml_string(XML.format(dt=dt))
    data = mujoco.MjData(model)
    data.ctrl[:] = 3.0                 # step command: 3 N on both actuators
    t, act = [0.0], [data.act.copy()]
    while data.time < 0.15:
        mujoco.mj_step(model, data)
        t.append(data.time)
        act.append(data.act.copy())    # act = the motor's current thrust
    act = np.array(act)
    tt = np.linspace(0, 0.15, 300)
    ax.plot(tt, 3 * (1 - np.exp(-tt / tau)), "--", color=plotstyle.REF, lw=1.2, label="exact solution")
    ax.plot(t, act[:, 0], "o-", ms=3, label="filter (Euler)")
    ax.plot(t, act[:, 1], "s-", ms=3, label="filterexact")
    ax.set_title(f"timestep = {dt*1000:.0f} ms, tau = 20 ms")
    ax.set_xlabel("time [s]")
    print(f"dt={dt}: act after one step: filter={act[1,0]:.3f}  filterexact={act[1,1]:.3f}")
axes[0].set_ylabel("rotor thrust (data.act) [N]")
axes[0].legend()
fig.savefig(plotstyle.IMG / "motor_lag.png")
