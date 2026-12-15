from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "double_pendulum.xml"))
data = mujoco.MjData(model)


def report(label):
    print(f"{label}: tip={data.site('tip').xpos}  sensors={data.sensordata}  "
          f"energy={data.energy.round(2)}  qacc={data.qacc.round(2)}")


data.qpos[:] = [np.pi / 2, 0.0]
data.qvel[:] = [1.0, 0.0]

mujoco.mj_kinematics(model, data)      # positions and orientations only
report("mj_kinematics")

mujoco.mj_forward(model, data)         # everything
report("mj_forward   ")
