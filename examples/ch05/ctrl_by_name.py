"""Three ways to address an actuator's entry in data.ctrl."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "two_link_arm.xml"))
data = mujoco.MjData(model)

print("nu =", model.nu, " ctrl shape =", data.ctrl.shape)
for i in range(model.nu):
    print(i, model.actuator(i).name, "ctrlrange", model.actuator_ctrlrange[i])

# 1) by index (fast, but you must know the order)
data.ctrl[0] = 1.5
# 2) by name through the named-access view
data.actuator("elbow_motor").ctrl = -0.5
# 3) look the index up once, then use it in your loop
elbow = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "elbow_motor")
print("elbow_motor has index", elbow)
data.ctrl[elbow] += 0.25

print("data.ctrl =", data.ctrl)
