from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "double_pendulum.xml"))
data = mujoco.MjData(model)

# Model side: constant properties, looked up by name
print("lower body id:  ", model.body("lower").id)
print("lower body mass:", model.body("lower").mass)
print("elbow axis:     ", model.joint("elbow").axis)
print("tip site size:  ", model.site("tip").size)

# Data side: the current state, looked up by name
data.joint("shoulder").qpos[0] = 0.5         # write through the view
data.joint("elbow").qvel[0] = -1.0
data.actuator("shoulder_motor").ctrl[0] = 0.0
print("qpos:", data.qpos, " qvel:", data.qvel)

mujoco.mj_forward(model, data)               # compute positions and sensors (lesson 3.6)
print("tip site position:", data.site("tip").xpos)
print("tip_pos sensor:   ", data.sensor("tip_pos").data)
print("lower body xpos:  ", data.body("lower").xpos)
