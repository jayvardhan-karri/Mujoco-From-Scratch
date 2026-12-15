"""Altitude control on the test rail: why we need D, feed-forward and I."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql


def run(kp, ki, kd, feedforward, seconds=6.0, dt_ctrl=0.004):
    model, data = ql.load_altitude_rig()
    mass = ql.total_mass(model)
    n_sub = round(dt_ctrl / model.opt.timestep)       # physics steps per control step
    pid = ql.PID(kp, ki, kd, out_min=-ql.G, out_max=24.0 / mass - ql.G)
    log = []
    while data.time < seconds:
        z = data.sensor("pos").data[2]
        vz = data.sensor("linvel").data[2]
        z_ref = 1.0 if data.time < 0.5 else 2.0        # step at t = 0.5 s
        acc = pid.update(z_ref - z, -vz, dt_ctrl)      # desired vertical acceleration
        thrust = mass * (acc + (ql.G if feedforward else 0.0))
        data.ctrl[:] = np.clip(thrust / 4, 0.0, 6.0)   # same thrust on all 4 rotors
        mujoco.mj_step(model, data, n_sub)
        log.append((data.time, z, z_ref))
    return np.array(log)


cases = {
    "P + feed-forward":          dict(kp=16, ki=0, kd=0, feedforward=True),
    "PD, no feed-forward":       dict(kp=16, ki=0, kd=8, feedforward=False),
    "PD + feed-forward":         dict(kp=16, ki=0, kd=8, feedforward=True),
    "PID, no feed-forward":      dict(kp=16, ki=12, kd=8, feedforward=False),
}
plotstyle.use()
fig, ax = plt.subplots(figsize=(8, 3.8))
for name, gains in cases.items():
    log = run(**gains)
    ax.plot(log[:, 0], log[:, 1], label=name)
    print(f"{name:22s} z at t=6 s: {log[-1, 1]:.3f} m   max z: {log[:, 1].max():.3f} m")
ax.plot(log[:, 0], log[:, 2], "--", color=plotstyle.REF, lw=1.2, label="setpoint")
ax.set_xlabel("time [s]")
ax.set_ylabel("height z [m]")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.savefig(plotstyle.IMG / "altitude_pid.png")
