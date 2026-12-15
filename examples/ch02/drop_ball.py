"""Drop a ball on the floor and print its height (lesson 2.2)."""
from pathlib import Path

import mujoco

xml_path = Path(__file__).parent / "hello_ball.xml"   # the XML file next to this script
model = mujoco.MjModel.from_xml_path(str(xml_path))
data = mujoco.MjData(model)

while data.time < 1.0:
    mujoco.mj_step(model, data)
    step = round(data.time / model.opt.timestep)
    if step % 50 == 0:                                  # print every 50 steps = 0.1 s
        print(f"t = {data.time:.1f} s   ball height z = {data.qpos[2]:.3f} m")
