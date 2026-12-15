from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "falling_box.xml"))
data = mujoco.MjData(model)

data.qpos[2] = 2.0                        # lift the box to 2 m
corner_z = data.site("corner").xpos[2]
print(f"corner height: {corner_z:.3f} m")
