"""Attach a gripper (one spec) to the wrist site of an arm (another spec)."""
import mujoco
from parts import make_arm, make_gripper
from snapshot import snapshot, IMG_DIR

arm = make_arm()
gripper = make_gripper()
print("arm bodies:    ", [b.name for b in arm.bodies])
print("gripper bodies:", [b.name for b in gripper.bodies])

wrist = arm.site("wrist")
arm.attach(gripper, prefix="gripper/", site=wrist)   # <- the whole lesson in one line

model = arm.compile()
names = lambda obj, n: [mujoco.mj_id2name(model, obj, i) for i in range(n)]
print("bodies:   ", names(mujoco.mjtObj.mjOBJ_BODY, model.nbody))
print("joints:   ", names(mujoco.mjtObj.mjOBJ_JOINT, model.njnt))
print("actuators:", names(mujoco.mjtObj.mjOBJ_ACTUATOR, model.nu))
print("materials:", names(mujoco.mjtObj.mjOBJ_MATERIAL, model.nmat))

# Add a floor and a light, pose the arm, close the gripper a bit, take a picture
arm.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1], rgba=[0.8, 0.85, 0.9, 1])
arm.worldbody.add_light(pos=[0, 0, 2], dir=[0, 0, -1])
model = arm.compile()
data = mujoco.MjData(model)
data.joint("pitch").qpos = 0.2
data.joint("elbow").qpos = 0.5
data.joint("gripper/left_slide").qpos = 0.015
data.joint("gripper/right_slide").qpos = 0.015
mujoco.mj_forward(model, data)
print("pinch point:", data.site("gripper/pinch").xpos.round(3))
snapshot(model, data, IMG_DIR / "ch07" / "attach_arm_gripper.png",
         lookat=[0.35, 0, 0.35], distance=1.3, azimuth=135, elevation=-15)
