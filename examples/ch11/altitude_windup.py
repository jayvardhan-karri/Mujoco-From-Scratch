"""Integrator windup: a big altitude step with saturated motors."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql


def run(anti_windup, seconds=7.0, dt_ctrl=0.004):
    model, data = ql.load_altitude_rig()
    mass = ql.total_mass(model)
    n_sub = round(dt_ctrl / model.opt.timestep)
    # the output limits are what the motors can really do (0..24 N in total)
    pid = ql.PID(kp=16, ki=12, kd=8, out_min=-ql.G, out_max=24.0 / mass - ql.G,
                 anti_windup=anti_windup)
    log = []
    while data.time < seconds:
        z = data.sensor("pos").data[2]
        vz = data.sensor("linvel").data[2]
        z_ref = 1.0 if data.time < 0.5 else 6.0          # a 5 m step
        acc = pid.update(z_ref - z, -vz, dt_ctrl)
        data.ctrl[:] = np.clip(mass * (acc + ql.G) / 4, 0.0, 6.0)
        mujoco.mj_step(model, data, n_sub)
        log.append((data.time, z, data.ctrl[0], pid.integral))
    return np.array(log)


plotstyle.use()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
for aw in [False, True]:
    log = run(aw)
    label = "with anti-windup" if aw else "no anti-windup"
    ax1.plot(log[:, 0], log[:, 1], label=label)
    ax2.plot(log[:, 0], log[:, 2], label=label)
    print(f"{label:17s}: max z = {log[:, 1].max():.2f} m, "
          f"max integral = {log[:, 3].max():.2f} m*s")
ax1.axhline(6.0, ls="--", color=plotstyle.REF, lw=1.2, label="setpoint")
ax1.set_ylabel("height z [m]")
ax1.legend()
ax2.set_ylabel("thrust per rotor [N]")
ax2.set_xlabel("time [s]")
fig.savefig(plotstyle.IMG / "altitude_windup.png")
