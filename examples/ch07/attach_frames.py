"""Place three copies of an arm+gripper robot in a world, using frames."""
import mujoco
from parts import make_arm, make_gripper
from snapshot import snapshot, IMG_DIR

# Build one robot: arm + gripper
robot = make_arm()
robot.attach(make_gripper(), prefix="gripper/", site=robot.site("wrist"))

# A world with a floor and a light
world = mujoco.MjSpec()
world.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], rgba=[0.8, 0.85, 0.9, 1])
world.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])

world.copy_during_attach = True          # we attach the same robot spec three times
for i in range(3):
    frame = world.worldbody.add_frame(pos=[0, 0.8 * (i - 1), 0], euler=[0, 0, 30 * (i - 1)])
    world.attach(robot, prefix=f"robot{i}/", frame=frame)

model = world.compile()
print("bodies:", model.nbody, " actuators:", model.nu)
print([model.actuator(i).name for i in range(model.nu)][5:10])

data = mujoco.MjData(model)
for i in range(3):
    data.joint(f"robot{i}/pitch").qpos = 0.3 * (i - 1)
    data.joint(f"robot{i}/elbow").qpos = 0.4
mujoco.mj_forward(model, data)
snapshot(model, data, IMG_DIR / "ch07" / "attach_three_robots.png",
         lookat=[0.4, 0, 0.3], distance=2.8, azimuth=200, elevation=-25)
