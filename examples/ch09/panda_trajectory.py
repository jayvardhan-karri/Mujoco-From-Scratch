"""Move the Panda through a list of joint-space poses with smooth (minimum-jerk) trajectories.

Logs desired vs actual joint angles and plots them (site/img/ch09/panda_tracking.png).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "franka_emika_panda" / "scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)

HOME = model.key("home").qpos[:7].copy()
POSES = [                                   # (7 joint angles in rad, gripper ctrl 0..255)
    (np.array([0.8, 0.4, 0.0, -1.8, 0.0, 2.2, 0.0]), 255),     # reach left, open
    (np.array([0.8, 0.6, 0.0, -1.9, 0.0, 2.5, 0.0]), 0),       # lower, close gripper
    (np.array([-0.8, 0.3, 0.0, -2.2, 0.0, 2.5, -1.5]), 0),     # swing right
    (HOME, 255),                                                # back home, open
]
SEGMENT_T = 2.0                             # seconds per move


def min_jerk(q_start, q_end, t, T):
    """Minimum-jerk interpolation: smooth start and stop (zero velocity and acceleration)."""
    s = np.clip(t / T, 0.0, 1.0)
    blend = 10 * s**3 - 15 * s**4 + 6 * s**5      # goes 0 -> 1 with an S shape
    return q_start + (q_end - q_start) * blend


log_t, log_des, log_act, log_finger = [], [], [], []
q_start = HOME
for q_goal, grip in POSES:
    t0 = data.time
    while data.time - t0 < SEGMENT_T:
        q_des = min_jerk(q_start, q_goal, data.time - t0, SEGMENT_T)
        data.ctrl[:7] = q_des               # position actuators: ctrl = target angle
        data.ctrl[7] = grip                 # gripper: 0 = closed, 255 = open
        mujoco.mj_step(model, data)
        log_t.append(data.time)
        log_des.append(q_des)
        log_act.append(data.qpos[:7].copy())
        log_finger.append(data.qpos[7] + data.qpos[8])     # opening width in m
    q_start = q_goal

t, des, act = np.array(log_t), np.array(log_des), np.array(log_act)
err = act - des
print("max |tracking error| per joint (rad):", np.abs(err).max(axis=0).round(4))
print("final error (rad):", err[-1].round(4))

fig, ax = plt.subplots(3, 1, figsize=(6.4, 6.4), sharex=True)
for j in (0, 1, 3):
    ax[0].plot(t, des[:, j], "--", color=f"C{j}")
    ax[0].plot(t, act[:, j], color=f"C{j}", label=f"joint{j + 1}")
ax[0].set_ylabel("angle (rad)")
ax[0].legend(loc="lower left", fontsize=8)
ax[0].set_title("dashed = desired, solid = actual")
ax[1].plot(t, err * 1000)
ax[1].set_ylabel("error (mrad)")
ax[1].legend([f"j{j + 1}" for j in range(7)], ncol=4, fontsize=7)
ax[2].plot(t, np.array(log_finger) * 1000)
ax[2].set_ylabel("gripper width (mm)")
ax[2].set_xlabel("time (s)")
fig.tight_layout()
fig.savefig(ROOT / "site" / "img" / "ch09" / "panda_tracking.png", dpi=110)
print("saved plot")
