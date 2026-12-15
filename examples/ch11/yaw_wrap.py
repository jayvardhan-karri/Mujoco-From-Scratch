"""The classic Euler-angle bug: turning from yaw +170 deg to -170 deg."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql


def fly(use_quaternion_error):
    model, data = ql.load_quadrotor()
    data.qpos[3:7] = ql.quat_from_euler(0, 0, np.radians(170))   # start facing +170 deg
    mujoco.mj_forward(model, data)                                 # update the sensors
    mass = ql.total_mass(model)
    mixer = ql.Mixer(ql.allocation_matrix(model), 0.0, 6.0)
    att = ql.AttitudeController(ql.body_inertia(model))
    ref_euler = np.radians([0.0, 0.0, -170.0])                    # turn to -170 deg
    quat_des = ql.quat_from_euler(*ref_euler)
    yaw_log = []
    while data.time < 4.0:
        s = ql.read_state(data)
        if use_quaternion_error:
            torque = att.torque(s["quat"], s["omega"], quat_des, 0.004)
        else:  # naive: subtract Euler angles
            angle_err = ref_euler - ql.euler_from_quat(s["quat"])
            torque = att.torque_from_error(angle_err, s["omega"], 0.004)
        data.ctrl[:] = mixer.mix(mass * ql.G, torque)
        mujoco.mj_step(model, data, 2)
        yaw_log.append((data.time, ql.yaw_from_quat(s["quat"])))
    log = np.array(yaw_log)
    log[:, 1] = np.degrees(np.unwrap(log[:, 1]))   # no jumps at +-180 for plotting
    return log


plotstyle.use()
fig, ax = plt.subplots(figsize=(8, 3.4))
for use_q, label in [(False, "naive Euler difference"), (True, "quaternion error")]:
    log = fly(use_q)
    ax.plot(log[:, 0], log[:, 1], label=label)
    print(f"{label:23s}: turned through {abs(log[-1, 1] - log[0, 1]):5.1f} deg")
ax.axhline(190, ls="--", color=plotstyle.REF, lw=1.2, label="-170 deg (= +190 deg)")
ax.axhline(-170, ls=":", color=plotstyle.REF, lw=1.2)
ax.set_xlabel("time [s]")
ax.set_ylabel("yaw, unwrapped [deg]")
ax.legend()
fig.savefig(plotstyle.IMG / "yaw_wrap.png")
