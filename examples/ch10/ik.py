"""Damped-least-squares inverse kinematics for a MuJoCo site (used by lessons 10.3 and 10.7).

    q = solve_ik(model, data, "ee", target_pos, target_quat=None, q_posture=None)

Works on a private MjData, so the simulation in `data` is never touched.
"""
import mujoco
import numpy as np


def orientation_error(target_quat, current_quat):
    """Rotation vector (world frame) that turns current_quat into target_quat."""
    conj, diff, err = np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_negQuat(conj, current_quat)          # inverse of the current orientation
    mujoco.mju_mulQuat(diff, target_quat, conj)     # diff * current = target
    mujoco.mju_quat2Vel(err, diff, 1.0)             # quaternion -> axis * angle
    return err


def solve_ik(model, data, site_name, target_pos, target_quat=None, q_posture=None,
             dofs=7, damping=0.05, posture_gain=0.1, tol=1e-4, max_iters=300):
    """Return joint angles (first `dofs` qpos entries) that put the site at the target.

    target_quat=None -> position only. q_posture -> preferred joint angles (nullspace task).
    Assumes the first `dofs` joints are hinges with qpos index == dof index (true for the Panda).
    """
    scratch = mujoco.MjData(model)                  # a private copy to experiment on
    scratch.qpos[:] = data.qpos                     # start from the current configuration
    site_id = model.site(site_name).id
    lo, hi = model.jnt_range[:dofs, 0], model.jnt_range[:dofs, 1]
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    for _ in range(max_iters):
        mujoco.mj_kinematics(model, scratch)        # FK for the current guess
        mujoco.mj_comPos(model, scratch)            # needed by mj_jacSite
        err = target_pos - scratch.site_xpos[site_id]
        mujoco.mj_jacSite(model, scratch, jacp, jacr, site_id)
        J = jacp[:, :dofs]
        if target_quat is not None:                 # stack orientation error and Jacobian
            err = np.concatenate([err, orientation_error(target_quat, scratch.site_xquat[site_id])])
            J = np.vstack([J, jacr[:, :dofs]])
        # Damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 err
        JJt = J @ J.T + damping**2 * np.eye(len(err))
        dq = J.T @ np.linalg.solve(JJt, err)
        dq_null = np.zeros(dofs)
        if q_posture is not None:                   # nullspace: drift toward a preferred pose
            null = np.eye(dofs) - np.linalg.pinv(J) @ J   # moves that don't disturb the site
            dq_null = null @ (posture_gain * (q_posture - scratch.qpos[:dofs]))
        if np.linalg.norm(err) < tol and np.linalg.norm(dq_null) < tol:
            break                                   # on target, and posture settled
        scratch.qpos[:dofs] = np.clip(scratch.qpos[:dofs] + dq + dq_null, lo, hi)  # limits
    return scratch.qpos[:dofs].copy(), np.linalg.norm(err)
