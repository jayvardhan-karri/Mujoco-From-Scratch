"""Run the physics at 500 Hz but the controller at a lower rate (zero-order hold)."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
model = mujoco.MjModel.from_xml_path(str(HERE / "pendulum.xml"))
TARGET, KP, KD = 1.0, 40.0, 3.0


def simulate(control_hz, duration=2.0):
    data = mujoco.MjData(model)
    decimation = round(1.0 / (control_hz * model.opt.timestep))   # physics steps per control step
    log = []
    step = 0
    while data.time < duration:
        if step % decimation == 0:                                  # controller "wakes up"
            data.ctrl[0] = KP * (TARGET - data.qpos[0]) - KD * data.qvel[0]
        mujoco.mj_step(model, data)                                 # ctrl is held in between
        step += 1
        log.append((data.time, data.qpos[0], data.actuator_force[0]))
    return np.array(log), decimation


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True)
for hz, color in [(500, "#257de0"), (50, "#f47230"), (10, "#00b894")]:
    log, dec = simulate(hz)
    print(f"{hz:4d} Hz control (every {dec:3d} physics steps): final angle {log[-1, 1]:.3f} rad,"
          f" max angle {log[:, 1].max():.3f} rad")
    ax1.plot(log[:, 0], log[:, 1], color=color, lw=2, label=f"{hz} Hz")
    ax2.step(log[:, 0], log[:, 2], color=color, lw=1.5, where="post", label=f"{hz} Hz")
ax1.axhline(TARGET, color="#666666", ls="--", lw=1)
ax1.set_ylabel("angle [rad]")
ax2.set_ylabel("applied torque [N·m]")
ax2.set_xlabel("time [s]")
ax1.legend(title="controller rate")
for ax in (ax1, ax2):
    ax.grid(color="#e7e7e7")
fig.tight_layout()
fig.savefig(HERE.parents[1] / "site" / "img" / "ch05" / "zoh_control.png", dpi=110)
