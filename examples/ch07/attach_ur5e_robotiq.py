"""Menagerie: attach the Robotiq 2F-85 gripper to the UR5e arm's attachment site."""
from pathlib import Path

import mujoco
from snapshot import snapshot, IMG_DIR

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"

arm = mujoco.MjSpec.from_file(str(MENAGERIE / "universal_robots_ur5e" / "scene.xml"))
gripper = mujoco.MjSpec.from_file(str(MENAGERIE / "robotiq_2f85" / "2f85.xml"))

site = arm.site("attachment_site")
print("attachment site lives in body:", site.parent.name)
arm.attach(gripper, prefix="gripper/", site=site)

model = arm.compile()
print("nbody", model.nbody, " nq", model.nq, " nu", model.nu, " nmesh", model.nmesh)
print("actuators:", [model.actuator(i).name for i in range(model.nu)])
print("keyframe 'home' qpos:", model.key("home").qpos)

data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
data.ctrl[model.actuator("gripper/fingers_actuator").id] = 0   # 0 = open, 255 = closed
mujoco.mj_forward(model, data)
print("pinch site at:", data.site("gripper/pinch").xpos.round(3))
snapshot(model, data, IMG_DIR / "ch07" / "ur5e_robotiq.png",
         lookat=[-0.05, 0.25, 0.4], distance=1.3, azimuth=150, elevation=-15)
