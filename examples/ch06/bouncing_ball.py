"""solref decides how a contact behaves: stiff or soft, dead or bouncy."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

XML = """
<mujoco>
  <option timestep="0.001"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" solref="{solref}"/>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.05" mass="0.1" solref="{solref}"/>
    </body>
  </worldbody>
</mujoco>
"""
cases = [("0.02 1", "default: 20 ms, critically damped", "#191919"),
         ("0.1 1", "soft: 100 ms, critically damped", "#00b894"),
         ("0.02 0.1", "bouncy: 20 ms, damping ratio 0.1", "#257de0"),
         ("-20000 -20", "direct: stiffness 20000, damping 20", "#f47230")]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.4), sharex=True)
for solref, label, color in cases:
    model = mujoco.MjModel.from_xml_string(XML.format(solref=solref))
    data = mujoco.MjData(model)
    t, z, pen = [], [], []
    while data.time < 3.0:
        mujoco.mj_step(model, data)
        t.append(data.time)
        z.append(data.qpos[2])
        pen.append(-1000 * min(0.0, data.qpos[2] - 0.05))      # penetration in mm
    z = np.array(z)
    after = z[np.array(t) > 0.5]                               # after the first impact
    impacts = np.sum((z[1:] < 0.05) & (z[:-1] >= 0.05))        # times the ball reached the floor
    print(f"solref={solref:11s}: deepest penetration {max(pen):5.1f} mm, "
          f"highest bounce {after.max():.3f} m, impacts in 3 s: {impacts}")
    ax1.plot(t, z, color=color, lw=1.5, label=f'"{solref}"  {label}')
    ax2.plot(t, pen, color=color, lw=1.5)
ax1.set_ylabel("ball height [m]")
ax2.set_ylabel("penetration [mm]")
ax2.set_xlabel("time [s]")
ax2.set_xlim(0.3, 1.5)
for ax in (ax1, ax2):
    ax.grid(color="#e7e7e7")
ax1.legend(fontsize=7.5, loc="upper right")
fig.tight_layout()
fig.savefig(Path(__file__).parents[2] / "site" / "img" / "ch06" / "bouncing_ball.png", dpi=110)
