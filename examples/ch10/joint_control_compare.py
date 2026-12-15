"""Track a joint trajectory with three torque controllers: PD, PD + gravity, computed torque."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda(torque=True)
HOME = model.key("home").qpos[:7].copy()
GOAL = np.array([0.6, 0.5, -0.3, -1.6, 0.4, 2.0, 0.0])
T = 1.5                                      # move duration (s); then hold until 2.5 s
KP, KD = 100.0, 20.0                         # same gains for every controller (KD = 2 sqrt(KP))
M = np.zeros((model.nv, model.nv))


def reference(t):
    """Min-jerk position, velocity and acceleration at time t."""
    s = min(t / T, 1.0)
    pos = 10 * s**3 - 15 * s**4 + 6 * s**5
    vel = (30 * s**2 - 60 * s**3 + 30 * s**4) / T if t < T else 0.0
    acc = (60 * s - 180 * s**2 + 120 * s**3) / T**2 if t < T else 0.0
    d = GOAL - HOME
    return HOME + d * pos, d * vel, d * acc


fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.8), sharex=True)
for name in ["PD", "PD + gravity comp", "computed torque"]:
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    log_t, log_err = [], []
    while data.time < 2.5:
        mujoco.mj_step1(model, data)              # fresh M and qfrc_bias for this state
        q_d, qd_d, qdd_d = reference(data.time)
        e, e_dot = q_d - data.qpos[:7], qd_d - data.qvel[:7]
        if name == "PD":
            tau = KP * e + KD * e_dot
        elif name == "PD + gravity comp":
            tau = KP * e + KD * e_dot + data.qfrc_bias[:7]
        else:                     # tau = M(q) (qdd_d + KP e + KD e_dot) + bias - passive
            mujoco.mj_fullM(model, data, M)       # dense 9x9 mass matrix (MuJoCo >= 3.10 signature)
            tau = M[:7, :7] @ (qdd_d + KP * e + KD * e_dot) + data.qfrc_bias[:7]
            tau -= data.qfrc_passive[:7]          # the model's joint damping is known too
        data.ctrl[:7] = tau                       # clipped to +-87 / +-12 N m by ctrlrange
        mujoco.mj_step2(model, data)
        log_t.append(data.time)
        log_err.append(e.copy())
    err = np.array(log_err)
    print(f"{name:18s} max |error| {np.abs(err).max():.4f} rad, "
          f"final |error| {np.abs(err[-1]).max():.5f} rad")
    ax[0].plot(log_t, err[:, 1], label=name)
    ax[1].plot(log_t, err[:, 3], label=name)
ax[0].set_ylabel("joint2 error (rad)")
ax[1].set_ylabel("joint4 error (rad)")
ax[1].set_xlabel("time (s)")
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parents[2] / "site/img/ch10/joint_control_compare.png", dpi=110)
