"""Close the loop on *estimated* state: noisy IMU + slow noisy position fixes.

Physics and IMU run at 1 kHz, the controller at 250 Hz, a GPS-like xy fix
arrives at 20 Hz and a barometer-like z reading at 50 Hz.
"""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql
from estimators import ComplementaryFilter, ImuModel, PositionFilter

ROUTE = [(2, 0, 1.0), (2, 2, 2.0), (0, 2, 1.0), (0, 0, 1.0)]   # 3 s per point


def fly(use_estimates, seconds=14.0):
    model, data = ql.load_quadrotor()
    model.opt.timestep = 0.001
    ctrl = ql.FlightController(model, dt=0.004)
    imu, att = ImuModel(seed=1), ComplementaryFilter()
    pos_filter = PositionFilter(data.sensor("pos").data)
    rng = np.random.default_rng(2)
    log, step = [], 0
    while data.time < seconds:
        gyro, accel = imu.read(data)                           # 1 kHz
        quat_est = att.update(gyro, accel, 0.001)
        pos_filter.predict(accel, quat_est, 0.001)
        true_pos = data.sensor("pos").data
        if step % 50 == 0:                                     # 20 Hz xy fix, 3 cm noise
            pos_filter.correct(true_pos[:2] + rng.normal(0, 0.03, 2), 0.05, slice(0, 2))
        if step % 20 == 0:                                     # 50 Hz baro, 8 cm noise
            pos_filter.correct(true_pos[2] + rng.normal(0, 0.08), 0.02, slice(2, 3))
        if step % 4 == 0:                                      # 250 Hz control
            if use_estimates:
                state = {"pos": pos_filter.pos.copy(), "vel": pos_filter.vel.copy(),
                         "quat": quat_est, "omega": gyro - att.bias}
            else:
                state = ql.read_state(data)                    # perfect knowledge
            target = ROUTE[min(int(data.time / 3.0), len(ROUTE) - 1)]
            data.ctrl[:] = ctrl.update(state, target)
            log.append([data.time, *true_pos, *pos_filter.pos, *target])
        mujoco.mj_step(model, data)
        step += 1
    return np.array(log)


plotstyle.use()
fig, axes = plt.subplots(3, 1, figsize=(8, 6.5), sharex=True)
for use_est, label in [(False, "ground-truth state"), (True, "estimated state")]:
    log = fly(use_est)
    settled = log[:, 0] % 3.0 > 2.0                    # last second at each waypoint
    err = np.linalg.norm(log[settled, 1:4] - log[settled, 7:10], axis=1)
    est_err = np.linalg.norm(log[:, 1:4] - log[:, 4:7], axis=1)
    print(f"{label:19s}: hover error RMS {np.sqrt(np.mean(err**2))*100:4.1f} cm, "
          f"max {err.max()*100:4.1f} cm | estimate error RMS {np.sqrt(np.mean(est_err**2))*100:4.1f} cm")
    for i, ax in enumerate(axes):
        ax.plot(log[:, 0], log[:, 1 + i], lw=1.4, label=label)
for i, ax in enumerate(axes):
    ax.plot(log[:, 0], log[:, 7 + i], "--", color=plotstyle.REF, lw=1.2, label="target")
    ax.set_ylabel(f"{'xyz'[i]} [m]")
axes[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
axes[-1].set_xlabel("time [s]")
fig.savefig(plotstyle.IMG / "fly_on_estimates.png")
