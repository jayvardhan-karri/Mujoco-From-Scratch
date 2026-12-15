"""Motor saturation: plain clipping vs a priority mixer (yaw is sacrificed first)."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql


def fly(priority):
    model, data = ql.load_quadrotor()
    mass = ql.total_mass(model)
    A = ql.allocation_matrix(model)
    mixer = ql.Mixer(A, 0.0, 6.0)
    # an aggressive yaw tuning so that the motors saturate
    att = ql.AttitudeController(ql.body_inertia(model), max_rate=(4, 4, 6))
    alt = ql.PID(kp=16, ki=4, kd=8)
    log = []
    while data.time < 3.0:
        s = ql.read_state(data)
        # t = 0.5 s: turn around (yaw 175 deg); t = 0.7 s: also roll 25 deg
        ref = np.radians([25 if data.time >= 0.7 else 0, 0, 175 if data.time >= 0.5 else 0])
        R = data.xmat[model.body("quad").id].reshape(3, 3)
        thrust = mass * (ql.G + alt.update(1 - s["pos"][2], -s["vel"][2], 0.004)) / max(R[2, 2], 0.5)
        torque = att.torque(s["quat"], s["omega"], ql.quat_from_euler(*ref), 0.004)
        if priority:
            f = mixer.mix(thrust, torque)
        else:  # naive: invert, then clip each motor independently
            f = np.clip(np.linalg.inv(A) @ [thrust, *torque], 0.0, 6.0)
        data.ctrl[:] = f
        mujoco.mj_step(model, data, 2)
        log.append([data.time, *np.degrees(ql.euler_from_quat(s["quat"])), s["pos"][2]])
    return np.array(log)


plotstyle.use()
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
for priority, label in [(False, "naive clipping"), (True, "priority mixer")]:
    log = fly(priority)
    axes[0].plot(log[:, 0], log[:, 1], label=label)
    axes[1].plot(log[:, 0], np.degrees(np.unwrap(np.radians(log[:, 3]))), label=label)
    axes[2].plot(log[:, 0], log[:, 4], label=label)
    after = log[log[:, 0] > 0.7]          # after the roll command
    print(f"{label:15s}: lowest roll after command {after[:, 1].min():5.1f} deg,"
          f" height {log[:, 4].min():.3f}..{log[:, 4].max():.3f} m")
for ax, title, ref in zip(axes, ["roll [deg]", "yaw [deg]", "height [m]"], [25, 175, 1.0]):
    ax.axhline(ref, ls="--", color=plotstyle.REF, lw=1.2)
    ax.set_title(title)
    ax.set_xlabel("time [s]")
axes[0].legend()
fig.savefig(plotstyle.IMG / "mixer_saturation.png")
