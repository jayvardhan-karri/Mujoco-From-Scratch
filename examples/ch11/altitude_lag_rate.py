"""How motor lag and control-loop rate limit how aggressive the gains can be."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql


def run(tau, rate_hz, kp=900.0, kd=60.0, seconds=1.5):
    """Small 2 cm altitude step with very stiff gains (omega_n = 30 rad/s)."""
    model, data = ql.load_altitude_rig()
    model.actuator_dynprm[:, 0] = tau          # motor time constant [s]
    mass = ql.total_mass(model)
    dt_ctrl = 1.0 / rate_hz
    n_sub = round(dt_ctrl / model.opt.timestep)
    pid = ql.PID(kp, 0.0, kd, out_min=-ql.G, out_max=24.0 / mass - ql.G)
    log = []
    while data.time < seconds:
        z = data.sensor("pos").data[2]
        vz = data.sensor("linvel").data[2]
        z_ref = 1.0 if data.time < 0.2 else 1.02
        acc = pid.update(z_ref - z, -vz, dt_ctrl)
        data.ctrl[:] = np.clip(mass * (acc + ql.G) / 4, 0.0, 6.0)
        mujoco.mj_step(model, data, n_sub)      # hold ctrl for n_sub physics steps
        log.append((data.time, (z - 1.0) * 100))   # height change in cm
    return np.array(log)


plotstyle.use()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
for tau in [0.0, 0.02, 0.06]:
    log = run(tau, 250)
    ax1.plot(log[:, 0], log[:, 1], label=f"tau = {tau*1000:.0f} ms")
    print(f"250 Hz, tau={tau*1000:3.0f} ms: peak {log[:, 1].max():5.2f} cm")
for rate in [500, 50, 20]:
    log = run(0.02, rate)
    ax2.plot(log[:, 0], log[:, 1], label=f"{rate} Hz")
    print(f"tau=20 ms, {rate:3d} Hz: peak {log[:, 1].max():5.2f} cm")
ax1.set_title("motor time constant (control at 250 Hz)")
ax2.set_title("control rate (tau = 20 ms)")
for ax in (ax1, ax2):
    ax.axhline(2.0, ls="--", color=plotstyle.REF, lw=1.2)
    ax.set_xlabel("time [s]")
    ax.legend()
ax1.set_ylabel("height above 1 m [cm]")
fig.savefig(plotstyle.IMG / "altitude_lag_rate.png")
