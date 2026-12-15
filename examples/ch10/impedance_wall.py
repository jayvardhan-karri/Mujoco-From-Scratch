"""Cartesian impedance control: push the gripper into a wall and feel the spring.

The target is moved 5 cm *behind* the wall surface (wall at x = 0.70 m, target x = 0.75 m). A stiff position controller would
push as hard as it can; an impedance controller pushes with roughly K * 0.05 newtons.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from ik import orientation_error
from panda_utils import panda_torque_spec

spec = panda_torque_spec()
spec.worldbody.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.75, 0, 0.4],
                        size=[0.05, 0.4, 0.4], rgba=[0.6, 0.6, 0.7, 1])   # surface at x = 0.7
model = spec.compile()
data = mujoco.MjData(model)
site, wall = model.site("ee").id, model.geom("wall").id
HOME = model.key("home").qpos[:7].copy()
FORWARD = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])   # gripper z axis -> world +x
jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))


def wall_force():
    """Total normal force (N) of all contacts that involve the wall."""
    total, f6 = 0.0, np.zeros(6)
    for i in range(data.ncon):
        if wall in data.contact[i].geom:
            mujoco.mj_contactForce(model, data, i, f6)
            total += f6[0]                      # f6[0] = normal component
    return total


fig, ax = plt.subplots(figsize=(6.4, 3.4))
for K in [300.0, 1000.0]:                       # translational stiffness (N/m)
    D = 2 * np.sqrt(K * 3.0)                    # damping for an assumed ~3 kg effective mass
    KR, DR = 30.0, 4.0                          # rotational stiffness (N m/rad) and damping
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    log_t, log_f = [], []
    while data.time < 4.0:
        mujoco.mj_step1(model, data)
        x_target = 0.55 + 0.20 * np.clip((data.time - 1.5) / 1.0, 0, 1)   # 0.55 -> 0.75 m
        target = np.array([x_target, 0.0, 0.45])
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        J = np.vstack([jacp[:, :7], jacr[:, :7]])               # 6x7
        twist = J @ data.qvel[:7]                               # [v; omega] of the site
        force = K * (target - data.site_xpos[site]) - D * twist[:3]
        torque = KR * orientation_error(FORWARD, data.site_xquat[site]) - DR * twist[3:]
        tau = J.T @ np.concatenate([force, torque]) + data.qfrc_bias[:7]
        # spare 7th DoF: weak pull toward home, projected so it doesn't disturb the gripper
        null = np.eye(7) - J.T @ np.linalg.pinv(J.T)
        tau += null @ (5.0 * (HOME - data.qpos[:7]) - 1.0 * data.qvel[:7])
        data.ctrl[:7] = tau
        mujoco.mj_step2(model, data)
        log_t.append(data.time)
        log_f.append(wall_force())
    f_end = np.mean(log_f[-250:])               # average over the last 0.5 s
    print(f"K = {K:6.0f} N/m: gripper x = {data.site_xpos[site][0]:.3f} m, "
          f"wall force = {f_end:5.1f} N,  K * (0.75 - x) = {K * (0.75 - data.site_xpos[site][0]):5.1f} N")
    ax.plot(log_t, log_f, label=f"K = {K:.0f} N/m")
ax.set(xlabel="time (s)", ylabel="wall contact force (N)")
ax.legend()
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parents[2] / "site/img/ch10/impedance_wall.png", dpi=110)
