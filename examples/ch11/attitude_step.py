"""Attitude step responses: cascaded angle -> rate control plus the mixer."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql

model, data = ql.load_quadrotor()
mass = ql.total_mass(model)
mixer = ql.Mixer(ql.allocation_matrix(model), f_min=0.0, f_max=6.0)
attitude = ql.AttitudeController(ql.body_inertia(model))
altitude = ql.PID(kp=16, ki=4, kd=8)
dt_ctrl = 0.004                                   # 250 Hz control loop
n_sub = round(dt_ctrl / model.opt.timestep)


def reference(t):
    """Desired roll, pitch, yaw [deg] as a function of time."""
    roll = 20 if 0.5 <= t < 2.0 else 0
    pitch = -15 if 2.5 <= t < 4.0 else 0
    yaw = 90 if t >= 4.5 else 0
    return np.array([roll, pitch, yaw], dtype=float)


log = []
while data.time < 6.5:
    s = ql.read_state(data)
    ref = reference(data.time)
    quat_des = ql.quat_from_euler(*np.radians(ref))
    # altitude hold; divide by cos(tilt) so tilting does not make us sink
    R = data.xmat[model.body("quad").id].reshape(3, 3)
    acc_z = altitude.update(1.0 - s["pos"][2], -s["vel"][2], dt_ctrl)
    thrust = mass * (ql.G + acc_z) / max(R[2, 2], 0.5)
    torque = attitude.torque(s["quat"], s["omega"], quat_des, dt_ctrl)
    data.ctrl[:] = mixer.mix(thrust, torque)
    mujoco.mj_step(model, data, n_sub)
    log.append([data.time, *ref, *np.degrees(ql.euler_from_quat(s["quat"])), s["pos"][2]])

log = np.array(log)
print(f"final z = {log[-1, 7]:.3f} m, min z = {log[:, 7].min():.3f} m")
for i, name in enumerate(["roll", "pitch", "yaw"]):
    print(f"{name:5s}: max {log[:, 4 + i].max():6.1f} deg, min {log[:, 4 + i].min():6.1f} deg")

plotstyle.use()
fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
for i, (ax, name) in enumerate(zip(axes, ["roll", "pitch", "yaw"])):
    ax.plot(log[:, 0], log[:, 1 + i], "--", color=plotstyle.REF, lw=1.2, label="reference")
    ax.plot(log[:, 0], log[:, 4 + i], color=plotstyle.COLORS[i], label="measured")
    ax.set_ylabel(f"{name} [deg]")
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("time [s]")
fig.savefig(plotstyle.IMG / "attitude_step.png")
