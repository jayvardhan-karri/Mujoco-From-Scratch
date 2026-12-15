"""Chapter 5 quiz solution: an IMU on a bobbing quadrotor, clean vs noisy."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
XML = """
<mujoco>
  <worldbody>
    <body name="quad" pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.02" mass="1"/>
      <site name="imu"/>
      <site name="t1" pos=" 0.15  0.15 0"/> <site name="t2" pos="-0.15  0.15 0"/>
      <site name="t3" pos="-0.15 -0.15 0"/> <site name="t4" pos=" 0.15 -0.15 0"/>
    </body>
  </worldbody>
  <actuator>
    <motor site="t1" gear="0 0 1 0 0 0"/> <motor site="t2" gear="0 0 1 0 0 0"/>
    <motor site="t3" gear="0 0 1 0 0 0"/> <motor site="t4" gear="0 0 1 0 0 0"/>
  </actuator>
  <sensor>
    <accelerometer name="accel" site="imu" noise="0.2"/>
    <gyro          name="gyro"  site="imu" noise="0.01"/>
  </sensor>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
rng = np.random.default_rng(1)
hover = 1.0 * 9.81 / 4
ACC_STD, ACC_BIAS = model.sensor("accel").noise[0], np.array([0.0, 0.0, 0.15])

log = []
while data.time < 3.0:
    data.ctrl[:] = hover * (1 + 0.1 * np.sin(2 * np.pi * 1.0 * data.time))   # bob up and down
    mujoco.mj_step(model, data)
    clean = data.sensor("accel").data.copy()
    noisy = clean + ACC_BIAS + rng.normal(0, ACC_STD, 3)
    log.append((data.time, clean[2], noisy[2], data.qpos[2]))
log = np.array(log)
print(f"accel z clean: min {log[:, 1].min():.3f}, max {log[:, 1].max():.3f} m/s^2")
print(f"noisy - clean: mean {np.mean(log[:, 2] - log[:, 1]):.3f}, std {np.std(log[:, 2] - log[:, 1]):.3f}")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(log[:, 0], log[:, 2], color="#84b9f3", lw=1, label="noisy + bias")
ax.plot(log[:, 0], log[:, 1], color="#1757ac", lw=2, label="simulated")
ax.set_xlabel("time [s]")
ax.set_ylabel("accelerometer z [m/s²]")
ax.grid(color="#e7e7e7")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(HERE.parents[1] / "site" / "img" / "ch05" / "ex_imu_hover.png", dpi=110)
