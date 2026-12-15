from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "joint_zoo.xml"))
data = mujoco.MjData(model)
data.qvel[5:11] = [0.5, 0, 0, 0, 0, 1.0]     # the free joint's 6 velocities

j = 3                                         # the free joint
qadr = model.jnt_qposadr[j]                   # 6
vadr = model.jnt_dofadr[j]                    # 5

print("WRONG qvel[qadr:qadr+6]:", data.qvel[qadr:qadr + 6])   # off by one, and too short
print("RIGHT qvel[vadr:vadr+6]:", data.qvel[vadr:vadr + 6])
