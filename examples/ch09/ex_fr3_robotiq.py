"""Exercise solution: a Robotiq 2F-85 on a Franka FR3, closed for one second."""
from pathlib import Path

import mujoco

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
fr3 = mujoco.MjSpec.from_file(str(MENAGERIE / "franka_fr3" / "fr3.xml"))
gripper = mujoco.MjSpec.from_file(str(MENAGERIE / "robotiq_2f85" / "2f85.xml"))
fr3.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC      # what the 2F-85 asks for
fr3.option.impratio = 10
fr3.attach(gripper, prefix="gripper/", site=fr3.site("attachment_site"))
fr3.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1])   # a floor

model = fr3.compile()
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
print("nu =", model.nu, [model.actuator(i).name for i in range(model.nu)])
data.actuator("gripper/fingers_actuator").ctrl = 255   # 255 = closed for the 2F-85
for _ in range(500):
    mujoco.mj_step(model, data)
print("pinch site at", data.site("gripper/pinch").xpos.round(3))
print("driver joint =", round(data.joint("gripper/right_driver_joint").qpos[0], 3), "rad")
