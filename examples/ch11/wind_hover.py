"""Holding position in wind: steady wind + a '1-cosine' gust, with and without integral action."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql

DIRECTION = np.array([np.cos(np.radians(30)), np.sin(np.radians(30)), 0.0])


def wind_speed(t):
    """8 m/s steady wind from t = 1 s, plus a 6 m/s 1-cosine gust between t = 6 and 8 s."""
    steady = 8.0 * min(max(t - 1.0, 0.0) / 0.5, 1.0)       # ramps up over 0.5 s
    gust = 0.0
    if 6.0 <= t <= 8.0:
        gust = 6.0 * 0.5 * (1 - np.cos(2 * np.pi * (t - 6.0) / 2.0))
    return steady + gust


def fly(use_integral, seconds=14.0):
    model, data = ql.load_quadrotor_in_air("ellipsoid")
    ctrl = ql.FlightController(model, dt=0.004, use_integral=use_integral)
    target = np.array([0.0, 0.0, 1.0])
    log = []
    while data.time < seconds:
        model.opt.wind[:] = wind_speed(data.time) * DIRECTION   # wind can change every step
        s = ql.read_state(data)
        data.ctrl[:] = ctrl.update(s, target)
        mujoco.mj_step(model, data, 2)
        log.append([data.time, np.linalg.norm(s["pos"] - target), wind_speed(data.time)])
    return np.array(log)


plotstyle.use()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, height_ratios=[1, 2])
for use_integral, label in [(False, "PD only (no integral)"), (True, "with integral")]:
    log = fly(use_integral)
    steady = log[(log[:, 0] > 4.5) & (log[:, 0] < 6.0)]
    print(f"{label:22s}: error in steady wind {steady[:, 1].mean()*100:5.1f} cm, "
          f"worst during gust {log[:, 1].max()*100:5.1f} cm, at the end {log[-1, 1]*100:4.1f} cm")
    ax2.plot(log[:, 0], log[:, 1] * 100, label=label)
ax1.plot(log[:, 0], log[:, 2], color=plotstyle.COLORS[3])
ax1.set_ylabel("wind [m/s]")
ax2.set_ylabel("position error [cm]")
ax2.set_xlabel("time [s]")
ax2.legend()
fig.savefig(plotstyle.IMG / "wind_hover.png")
