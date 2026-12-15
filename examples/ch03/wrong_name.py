from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "double_pendulum.xml"))
data = mujoco.MjData(model)

print(data.joint("elbw").qpos)     # typo: should be "elbow"
