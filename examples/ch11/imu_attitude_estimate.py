"""Estimating attitude from a noisy, biased 1 kHz IMU: gyro-only vs complementary filter."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql
from estimators import ComplementaryFilter, ImuModel

model, data = ql.load_quadrotor()
model.opt.timestep = 0.001                    # physics (and IMU) at 1 kHz
ctrl = ql.FlightController(model, dt=0.004)   # controller at 250 Hz, uses ground truth
imu = ImuModel()
gyro_only = ComplementaryFilter(kp=0.0, ki=0.0)   # kp = 0: pure gyro integration
comp = ComplementaryFilter(kp=0.5, ki=0.05)
route = [(2, 0, 1.0), (2, 2, 1.5), (0, 2, 1.0), (0, 0, 1.0)] * 2   # 2.5 s per point

log = []
step = 0
while data.time < 20.0:
    gyro, accel = imu.read(data)              # every physics step = 1 kHz
    q_gyro = gyro_only.update(gyro, accel, model.opt.timestep)
    q_comp = comp.update(gyro, accel, model.opt.timestep)
    if step % 4 == 0:                         # 250 Hz control
        target = route[min(int(data.time / 2.5), len(route) - 1)]
        data.ctrl[:] = ctrl.update(ql.read_state(data), target)
    true_rpy = ql.euler_from_quat(data.sensor("quat").data)
    log.append([data.time, *np.degrees(true_rpy), *np.degrees(ql.euler_from_quat(q_gyro)),
                *np.degrees(ql.euler_from_quat(q_comp))])
    mujoco.mj_step(model, data)
    step += 1

log = np.array(log)
print("gyro bias (true)     :", imu.gyro_bias.round(4), "rad/s")
print("gyro bias (estimated):", comp.bias.round(4), "rad/s")
for name, cols in [("gyro only", slice(4, 6)), ("complementary", slice(7, 9))]:
    err = np.abs(log[:, cols] - log[:, 1:3])
    print(f"{name:14s}: roll/pitch error  max {err.max():5.2f} deg, "
          f"mean {err.mean():5.2f} deg, at t=20 s {err[-1].round(2)} deg")

plotstyle.use()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
for ax, i, name in [(ax1, 1, "roll"), (ax2, 2, "pitch")]:
    ax.plot(log[:, 0], log[:, i], color=plotstyle.REF, lw=2.5, label="ground truth")
    ax.plot(log[:, 0], log[:, i + 3], label="gyro only (drifts)")
    ax.plot(log[:, 0], log[:, i + 6], lw=1.2, label="complementary filter")
    ax.set_ylabel(f"{name} [deg]")
ax1.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax2.set_xlabel("time [s]")
fig.savefig(plotstyle.IMG / "imu_attitude_estimate.png")
