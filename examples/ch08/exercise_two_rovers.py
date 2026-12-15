"""Chapter 8 exercise solution: two rovers facing each other in a randomised arena."""
from pathlib import Path

import mujoco
import numpy as np
from make_arena import make_arena
from snapshot import snapshot, IMG_DIR

ROVER_XML = Path(__file__).parent / "include_demo" / "rover" / "rover.xml"

red = mujoco.MjSpec.from_file(str(ROVER_XML))
red.geom("chassis").rgba = [0.9, 0.1, 0.1, 1]                     # edit before attaching
blue = mujoco.MjSpec.from_file(str(ROVER_XML))
blue.geom("chassis").rgba = [0.2, 0.4, 0.9, 1]
arena = make_arena(red, prefix="red/", pos=(-1.5, -0.3, 0), yaw=0, n_random_boxes=4, seed=7)
arena.attach(blue, prefix="blue/", frame=arena.worldbody.add_frame(pos=[1.5, -0.3, 0], euler=[0, 0, 180]))

model = arena.compile()
data = mujoco.MjData(model)
print("actuators:", [model.actuator(i).name for i in range(model.nu)])

mujoco.mj_forward(model, data)                                   # compute xpos before reading it
data.ctrl[:] = 8.0                                               # everyone forward
start = np.linalg.norm(data.body("red/rover").xpos - data.body("blue/rover").xpos)
while data.time < 1.5:
    mujoco.mj_step(model, data)
gap = np.linalg.norm(data.body("red/rover").xpos - data.body("blue/rover").xpos)
print(f"distance between rovers: {start:.2f} m -> {gap:.2f} m")
snapshot(model, data, IMG_DIR / "ch08" / "exercise_two_rovers.png", lookat=[0, 0, 0], distance=7.6,
         azimuth=90, elevation=-90, width=480, height=480, orthographic=True)
