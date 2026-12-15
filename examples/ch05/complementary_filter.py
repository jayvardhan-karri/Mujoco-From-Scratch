"""Estimate pitch from a noisy, biased IMU with a complementary filter."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
model = mujoco.MjModel.from_xml_path(str(HERE / "imu_rig.xml"))
data = mujoco.MjData(model)
rng = np.random.default_rng(seed=0)
dt = model.opt.timestep
GYRO_STD, ACCEL_STD = model.sensor("gyro").noise[0], model.sensor("accel").noise[0]
GYRO_BIAS0, BIAS_DRIFT = 0.1, 0.003               # bias 0.1 rad/s, warming up by 0.003 rad/s per s
TAU = 0.5                                         # filter time constant [s]
alpha = TAU / (TAU + dt)                          # ~0.996: trust the gyro short-term



def read_gyro_y():
    bias = GYRO_BIAS0 + BIAS_DRIFT * data.time            # the bias slowly changes
    return data.sensor("gyro").data[1] + bias + rng.normal(0, GYRO_STD)


# Phase 1: keep still for 1 s and average the gyro to estimate its bias.
samples = []
while data.time < 1.0:
    mujoco.mj_step(model, data)
    samples.append(read_gyro_y())
bias_estimate = np.mean(samples)
print(f"estimated gyro bias {bias_estimate:.4f} rad/s (true value at t = 0.5 s: {GYRO_BIAS0 + BIAS_DRIFT * 0.5})")

# Phase 2: rock the rig and run three estimators.
gyro_only = comp = 0.0                            # both estimators start at 0 rad
log = []
while data.time < 11.0:
    data.ctrl[0] = 0.4 * np.sin(2 * np.pi * 0.5 * (data.time - 1.0))
    mujoco.mj_step(model, data)
    # --- the sensors a real flight controller would get -------------------
    gyro_y = read_gyro_y() - bias_estimate
    ax, _, az = data.sensor("accel").data + rng.normal(0, ACCEL_STD, 3)
    # --- three estimators -------------------------------------------------
    gyro_only += gyro_y * dt                      # integrate the rate: drifts
    accel_pitch = np.arctan2(-ax, az)             # gravity direction: noisy
    comp = alpha * (comp + gyro_y * dt) + (1 - alpha) * accel_pitch
    # --- ground truth from the framequat sensor (pure rotation about y) ---
    qw, _, qy, _ = data.sensor("quat").data
    truth = 2 * np.arctan2(qy, qw)
    log.append((data.time, truth, gyro_only, accel_pitch, comp))

log = np.array(log)
for col, name in [(2, "gyro only"), (3, "accel only"), (4, "complementary")]:
    rms = np.sqrt(np.mean((log[:, col] - log[:, 1]) ** 2))
    print(f"{name:14s} RMS error {np.degrees(rms):6.2f} deg, final error "
          f"{np.degrees(log[-1, col] - log[-1, 1]):+6.2f} deg")

fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.plot(log[:, 0], log[:, 3], color="#b6d5f8", lw=1, label="accel only")
ax.plot(log[:, 0], log[:, 2], color="#ec4647", lw=2, label="gyro only")
ax.plot(log[:, 0], log[:, 4], color="#257de0", lw=2, label="complementary")
ax.plot(log[:, 0], log[:, 1], color="#191919", lw=1.2, ls="--", label="truth")
ax.set_xlabel("time [s]")
ax.set_ylabel("pitch [rad]")
ax.grid(color="#e7e7e7")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4, fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(HERE.parents[1] / "site" / "img" / "ch05" / "complementary_filter.png", dpi=110)
