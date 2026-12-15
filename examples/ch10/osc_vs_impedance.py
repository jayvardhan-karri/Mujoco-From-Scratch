"""Track a straight-line gripper motion with (a) Jacobian-transpose impedance and (b) OSC."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from ik import orientation_error
from panda_utils import load_panda

model, data = load_panda(torque=True)
site = model.site("ee").id
HOME = model.key("home").qpos[:7].copy()
HOME_QUAT = data.site_xquat[site].copy()             # keep the home orientation
P0 = data.site_xpos[site].copy()
P1 = P0 + np.array([-0.15, 0.30, -0.25])           # 44 cm diagonal move in 1 s
jacp, jacr, M = np.zeros((3, model.nv)), np.zeros((3, model.nv)), np.zeros((model.nv,) * 2)
jdp, jdr = np.zeros((3, model.nv)), np.zeros((3, model.nv))      # for the Jacobian derivative
KP, KD = 400.0, 40.0                                # task-space gains (1/s^2, 1/s)


def reference(t, T=1.0):
    s = min(t / T, 1.0)
    pos = P0 + (P1 - P0) * (10 * s**3 - 15 * s**4 + 6 * s**5)
    vel = (P1 - P0) * (30 * s**2 - 60 * s**3 + 30 * s**4) / T if t < T else np.zeros(3)
    acc = (P1 - P0) * (60 * s - 180 * s**2 + 120 * s**3) / T**2 if t < T else np.zeros(3)
    return pos, vel, acc


fig, ax = plt.subplots(figsize=(6.4, 3.4))
for name in ["impedance (J^T F)", "OSC (J^T Lambda a)"]:
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    log_t, log_e = [], []
    while data.time < 1.5:
        mujoco.mj_step1(model, data)
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        J = np.vstack([jacp[:, :7], jacr[:, :7]])
        mujoco.mj_fullM(model, data, M)
        Minv = np.linalg.inv(M[:7, :7])
        Lam = np.linalg.inv(J @ Minv @ J.T)         # task-space mass matrix (6x6)
        x_d, v_d, a_d = reference(data.time)
        twist = J @ data.qvel[:7]
        e = np.concatenate([x_d - data.site_xpos[site],
                            orientation_error(HOME_QUAT, data.site_xquat[site])])
        e_dot = np.concatenate([v_d, np.zeros(3)]) - twist
        if name.startswith("impedance"):           # spring-damper force, "mass" guessed as 3 kg
            F = 3.0 * (KP * e + KD * e_dot)
        else:                                       # desired acceleration, scaled by true Lambda
            # Jdot @ qdot: the gripper accelerates a bit even at constant joint speeds
            mujoco.mj_jacDot(model, data, jdp, jdr, data.site_xpos[site], model.site_bodyid[site])
            Jdqd = np.vstack([jdp[:, :7], jdr[:, :7]]) @ data.qvel[:7]
            F = Lam @ (np.concatenate([a_d, np.zeros(3)]) + KP * e + KD * e_dot - Jdqd)
        tau = J.T @ F + data.qfrc_bias[:7] - data.qfrc_passive[:7]   # gravity, Coriolis, damping
        Jbar = Minv @ J.T @ Lam                     # dynamically consistent pseudo-inverse
        null = np.eye(7) - J.T @ Jbar.T             # torques that don't disturb the gripper
        tau += null @ (10.0 * (HOME - data.qpos[:7]) - 2.0 * data.qvel[:7])
        data.ctrl[:7] = tau
        mujoco.mj_step2(model, data)
        log_t.append(data.time)
        log_e.append(np.linalg.norm(e[:3]) * 1000)
    print(f"{name:20s} max position error {max(log_e):6.2f} mm, final {log_e[-1]:.3f} mm")
    ax.plot(log_t, log_e, label=name)

mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_forward(model, data)
mujoco.mj_jacSite(model, data, jacp, jacr, site)
mujoco.mj_fullM(model, data, M)
Lam_pos = np.linalg.inv(jacp[:, :7] @ np.linalg.inv(M[:7, :7]) @ jacp[:, :7].T)
print("felt mass at home along x, y, z (kg):", np.diag(Lam_pos).round(2))
ax.set(xlabel="time (s)", ylabel="position error (mm)")
ax.legend()
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parents[2] / "site/img/ch10/osc_vs_impedance.png", dpi=110)
