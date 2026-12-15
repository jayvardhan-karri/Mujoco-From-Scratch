"""Build a pendulum (floor, light, body, hinge, capsule, site, camera) in code."""
import mujoco
import numpy as np

spec = mujoco.MjSpec()
spec.modelname = "pendulum"
world = spec.worldbody

world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1])
world.add_light(name="sun", pos=[0, 0, 3], dir=[0, 0, -1])
world.add_camera(name="side", pos=[0, -2.5, 1.0], xyaxes=[1, 0, 0, 0, 0.4, 1])

arm = world.add_body(name="arm", pos=[0, 0, 1.2])
arm.add_joint(name="hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0])
arm.add_geom(
    name="rod",
    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
    fromto=[0, 0, 0, 0.5, 0, 0],   # a 0.5 m rod pointing along +x
    size=[0.03, 0, 0],             # capsule: only the radius matters with fromto
    rgba=[0.9, 0.5, 0.1, 1],
)
arm.add_site(name="tip", pos=[0.5, 0, 0], size=[0.04, 0, 0])

model = spec.compile()
data = mujoco.MjData(model)
print("nbody", model.nbody, "njnt", model.njnt, "ngeom", model.ngeom,
      "nsite", model.nsite, "ncam", model.ncam)
print("rod mass (kg):", round(model.body("arm").mass[0], 3))

while data.time < 1.0:
    mujoco.mj_step(model, data)
angle = np.degrees(data.joint("hinge").qpos[0])
print(f"after 1 s: hinge angle = {angle:.1f} deg, tip z = {data.site('tip').xpos[2]:.3f} m")
