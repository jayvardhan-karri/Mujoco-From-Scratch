"""PD vs PID vs PID with anti-windup, with a torque-limited motor and no gravity model."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
model = mujoco.MjModel.from_xml_path(str(HERE / "pendulum.xml"))
TARGET, KP, KI, KD = 2.0, 40.0, 60.0, 6.4
TAU_MAX = 6.0                                    # our motor's torque limit [N m]
dt = model.opt.timestep


def run(ki, antiwindup, duration=4.0):
    data = mujoco.MjData(model)
    integral = 0.0
    log = []
    while data.time < duration:
        error = TARGET - data.qpos[0]
        unclipped = KP * error + ki * integral - KD * data.qvel[0]
        torque = np.clip(unclipped, -TAU_MAX, TAU_MAX)
        # Anti-windup ("conditional integration"): only integrate while the motor
        # is NOT saturated, or when integrating would pull us out of saturation.
        if not antiwindup or torque == unclipped or np.sign(error) != np.sign(unclipped):
            integral += error * dt
        data.ctrl[0] = torque
        mujoco.mj_step(model, data)
        log.append((data.time, data.qpos[0], integral))
    return np.array(log)


fig, ax = plt.subplots(figsize=(6.4, 3.8))
cases = [("PD (ki = 0)", 0.0, False, "#f47230"),
         ("PID, no anti-windup", KI, False, "#ec4647"),
         ("PID + anti-windup", KI, True, "#257de0")]
for label, ki, aw, color in cases:
    log = run(ki, aw)
    peak_integral = f"{log[:, 2].max():.3f}" if ki else "-"
    print(f"{label:20s} peak {log[:, 1].max():.3f} rad, final {log[-1, 1]:.3f} rad,"
          f" largest integral {peak_integral}")
    ax.plot(log[:, 0], log[:, 1], color=color, lw=2, label=label)
ax.axhline(TARGET, color="#666666", ls="--", lw=1, label="target")
ax.set_xlabel("time [s]")
ax.set_ylabel("angle [rad]")
ax.grid(color="#e7e7e7")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(HERE.parents[1] / "site" / "img" / "ch05" / "pid_antiwindup.png", dpi=110)
