"""A 'magnet' gripper: switch a weld constraint on and off at runtime."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "magnet.xml"))
data = mujoco.MjData(model)
grab = model.eq("grab").id


def magnet_target(t):
    """Where the magnet should be at time t: down, up, sideways."""
    if t < 1.0:
        return np.array([0.0, 0.0, 0.3 - 0.23 * t])          # lower to z = 0.07
    if t < 2.0:
        return np.array([0.3 * (t - 1.0), 0.0, 0.07 + 0.23 * (t - 1.0)])
    return np.array([0.3, 0.0, 0.3])


def switch_on_weld():
    """Weld the box to the magnet in its CURRENT relative pose."""
    p_mag, q_mag = data.body("magnet").xpos, data.body("magnet").xquat
    p_box, q_box = data.body("box").xpos, data.body("box").xquat
    q_mag_inv = np.zeros(4)
    mujoco.mju_negQuat(q_mag_inv, q_mag)
    rel_pos, rel_quat = np.zeros(3), np.zeros(4)
    mujoco.mju_rotVecQuat(rel_pos, p_box - p_mag, q_mag_inv)  # box position in magnet frame
    mujoco.mju_mulQuat(rel_quat, q_mag_inv, q_box)            # box orientation in magnet frame
    model.eq_data[grab, 3:6] = rel_pos                         # relpose: position part
    model.eq_data[grab, 6:10] = rel_quat                       # relpose: quaternion part
    data.eq_active[grab] = 1


state = "approach"
while data.time < 3.5:
    data.mocap_pos[0] = magnet_target(data.time)
    if state == "approach" and data.time >= 1.0:
        switch_on_weld()
        state = "carry"
        print(f"t={data.time:.2f} s  magnet ON,  box at {np.round(data.body('box').xpos, 3)}")
    if state == "carry" and data.time >= 2.5:
        data.eq_active[grab] = 0
        state = "released"
        print(f"t={data.time:.2f} s  magnet OFF, box at {np.round(data.body('box').xpos, 3)}")
    mujoco.mj_step(model, data)

print(f"t={data.time:.2f} s  box rests at {np.round(data.body('box').xpos, 3)}")
