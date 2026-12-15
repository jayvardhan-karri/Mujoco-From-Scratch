"""Position control: fly from (0, 0, 1) to (3, 2, 2) and turn to face 45 degrees."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql

model, data = ql.load_quadrotor()
mass = ql.total_mass(model)
mixer = ql.Mixer(ql.allocation_matrix(model), 0.0, 6.0)
attitude = ql.AttitudeController(ql.body_inertia(model))
position = ql.PositionController()
dt = 0.004
target, yaw_target = np.array([3.0, 2.0, 2.0]), np.radians(45)

log = []
while data.time < 6.0:
    s = ql.read_state(data)
    acc_des = position.acceleration(s["pos"], s["vel"], target, dt=dt)    # outer loops
    thrust, quat_des = ql.thrust_and_attitude(acc_des, yaw_target, mass, s["quat"])
    torque = attitude.torque(s["quat"], s["omega"], quat_des, dt)        # inner loops
    data.ctrl[:] = mixer.mix(thrust, torque)
    mujoco.mj_step(model, data, round(dt / model.opt.timestep))
    tilt = np.degrees(np.arccos(data.xmat[model.body("quad").id][8]))
    log.append([data.time, *s["pos"], tilt, np.linalg.norm(s["vel"])])

log = np.array(log)
err = np.linalg.norm(log[:, 1:4] - target, axis=1)
print(f"max speed {log[:, 5].max():.2f} m/s, max tilt {log[:, 4].max():.1f} deg")
print(f"within 5 cm of the target after {log[np.nonzero(err > 0.05)[0][-1], 0]:.2f} s")
print(f"final position {log[-1, 1:4].round(3)}, final yaw "
      f"{np.degrees(ql.yaw_from_quat(data.sensor('quat').data)):.1f} deg")

plotstyle.use()
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
for i, name in enumerate("xyz"):
    ax1.plot(log[:, 0], log[:, 1 + i], label=name)
    ax1.axhline(target[i], ls="--", lw=1, color=plotstyle.COLORS[i])
ax1.set_ylabel("position [m]")
ax1.legend(ncol=3)
ax2.plot(log[:, 0], log[:, 4], color=plotstyle.COLORS[3])
ax2.set_ylabel("tilt [deg]")
ax3.plot(log[:, 0], log[:, 5], color=plotstyle.COLORS[4])
ax3.set_ylabel("speed [m/s]")
ax3.set_xlabel("time [s]")
fig.savefig(plotstyle.IMG / "position_step.png")
