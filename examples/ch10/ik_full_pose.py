"""IK for position AND orientation: put the gripper at a point, pointing straight down."""
import mujoco
import numpy as np

from ik import solve_ik
from panda_utils import load_panda

model, data = load_panda()
site_id = model.site("ee").id
np.set_printoptions(precision=3, suppress=True)
print("home ee quat:", data.site_xquat[site_id])

target_pos = np.array([0.5, -0.25, 0.15])
target_quat = np.array([0.0, 1.0, 0.0, 0.0])     # 180 deg about x: site z axis -> world -z


def report(label, q):
    data.qpos[:7] = q
    mujoco.mj_kinematics(model, data)
    z_axis = data.site_xmat[site_id].reshape(3, 3)[:, 2]
    tilt = np.degrees(np.arccos(np.clip(-z_axis[2], -1, 1)))   # angle from straight down
    print(f"{label}: pos error {np.linalg.norm(target_pos - data.site_xpos[site_id]) * 1000:.3f}"
          f" mm, gripper tilt {tilt:5.2f} deg, quat {data.site_xquat[site_id]}")


q_pos_only, _ = solve_ik(model, data, "ee", target_pos)
report("position only     ", q_pos_only)
q_full, err = solve_ik(model, data, "ee", target_pos, target_quat)
report("position + orient.", q_full)
print("joint solution:", q_full)
