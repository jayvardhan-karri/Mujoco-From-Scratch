"""P, PD and PD + gravity compensation on a motor-driven pendulum."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
model = mujoco.MjModel.from_xml_path(str(HERE / "pendulum.xml"))
TARGET = 1.0                                   # rad (about 57 degrees)


def run(kp, kd, gravity_comp, duration=3.0):
    data = mujoco.MjData(model)
    log = []
    while data.time < duration:
        error = TARGET - data.qpos[0]
        torque = kp * error - kd * data.qvel[0]
        if gravity_comp:
            torque += data.qfrc_bias[0]        # torque that exactly cancels gravity
        data.ctrl[0] = torque
        mujoco.mj_step(model, data)
        log.append((data.time, data.qpos[0]))
    return np.array(log)


def metrics(log):
    t, q = log[:, 0], log[:, 1]
    overshoot = max(0.0, (q.max() - TARGET) / TARGET * 100)      # percent
    outside = np.abs(q - TARGET) > 0.02 * abs(TARGET)            # outside the 2 % band?
    if outside[-1]:
        settle = "never"                                         # still outside at the end
    else:
        settle = f"{t[np.nonzero(outside)[0][-1]]:.2f} s"          # last time it was outside
    return q[-1], overshoot, settle


cases = [("P only      kp=40",       40, 0, False, "#ec4647"),
         ("PD          kp=40 kd=3",  40, 3, False, "#f47230"),
         ("PD + grav.  kp=40 kd=3",  40, 3, True,  "#257de0")]
fig, ax = plt.subplots(figsize=(6.4, 4.4))
print(f"{'controller':24s} final   overshoot  settling(2%)")
for label, kp, kd, grav, color in cases:
    log = run(kp, kd, grav)
    final, over, settle = metrics(log)
    print(f"{label:24s} {final:.3f}  {over:6.1f} %   {settle}")
    ax.plot(log[:, 0], log[:, 1], color=color, lw=2, label=" ".join(label.split()))
ax.axhline(TARGET, color="#666666", ls="--", lw=1, label="target")
ax.set_xlabel("time [s]")
ax.set_ylabel("angle [rad]")
ax.grid(color="#e7e7e7")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
fig.tight_layout()
fig.savefig(HERE.parents[1] / "site" / "img" / "ch05" / "pd_three_controllers.png", dpi=110)
