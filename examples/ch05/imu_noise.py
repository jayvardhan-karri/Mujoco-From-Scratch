"""Turn perfect simulated IMU readings into realistic ones: noise + bias."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
model = mujoco.MjModel.from_xml_path(str(HERE / "imu_rig.xml"))
data = mujoco.MjData(model)
rng = np.random.default_rng(seed=0)          # seeded: same "random" noise every run

# Use the XML noise attribute as our standard deviations (MuJoCo only stores them).
GYRO_STD = model.sensor("gyro").noise[0]     # rad/s
ACCEL_STD = model.sensor("accel").noise[0]   # m/s^2
GYRO_BIAS = np.array([0.0, 0.1, 0.0])       # a constant offset, rad/s


def read_imu(data):
    gyro = data.sensor("gyro").data + GYRO_BIAS + rng.normal(0.0, GYRO_STD, 3)
    accel = data.sensor("accel").data + rng.normal(0.0, ACCEL_STD, 3)
    return gyro, accel


log = []
while data.time < 2.0:
    data.ctrl[0] = 0.4 * np.sin(2 * np.pi * 0.5 * data.time)     # rock the gimbal +-0.4 rad
    mujoco.mj_step(model, data)
    gyro, accel = read_imu(data)
    log.append((data.time, data.sensor("gyro").data[1], gyro[1],
                data.sensor("accel").data[0], accel[0]))
log = np.array(log)
print(f"gyro y : true mean {log[:, 1].mean():+.4f}, noisy mean {log[:, 2].mean():+.4f} rad/s")
print(f"accel x: noise std measured {np.std(log[:, 4] - log[:, 3]):.3f} m/s^2")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.4), sharex=True)
ax1.plot(log[:, 0], log[:, 2], color="#84b9f3", lw=1, label="noisy + bias")
ax1.plot(log[:, 0], log[:, 1], color="#1757ac", lw=2, label="simulated (perfect)")
ax1.set_ylabel("gyro y [rad/s]")
ax2.plot(log[:, 0], log[:, 4], color="#f4a582", lw=1, label="noisy")
ax2.plot(log[:, 0], log[:, 3], color="#c4501b", lw=2, label="simulated (perfect)")
ax2.set_ylabel("accel x [m/s²]")
ax2.set_xlabel("time [s]")
for ax in (ax1, ax2):
    ax.grid(color="#e7e7e7")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(HERE.parents[1] / "site" / "img" / "ch05" / "imu_noise.png", dpi=110)
