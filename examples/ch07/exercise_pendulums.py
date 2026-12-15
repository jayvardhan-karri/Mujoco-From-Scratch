"""Chapter 7 exercise solution: five pendulums of random length, attached to frames in a row."""
import mujoco
import numpy as np


def make_pendulum(length):
    spec = mujoco.MjSpec()
    rod = spec.worldbody.add_body(name="rod")
    rod.add_joint(name="hinge", axis=[0, 1, 0])
    rod.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, -length], size=[0.02, 0, 0])
    return spec


rng = np.random.default_rng(seed=0)
world = mujoco.MjSpec()
lengths = rng.uniform(0.2, 0.8, size=5)
for i, length in enumerate(lengths):
    frame = world.worldbody.add_frame(pos=[0.3 * i, 0, 1.0])
    world.attach(make_pendulum(length), prefix=f"p{i}/", frame=frame)   # a new spec each time

model = world.compile()
data = mujoco.MjData(model)
data.qpos[:] = np.radians(30)              # every hinge starts at 30 degrees
while data.time < 1.0:
    mujoco.mj_step(model, data)

for i, length in enumerate(lengths):
    angle = np.degrees(data.joint(f"p{i}/hinge").qpos[0])
    print(f"p{i}: length {length:.2f} m -> angle after 1 s: {angle:6.1f} deg")
