"""Reading sensors by name, and WHEN sensordata is up to date."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "sensor_tour.xml"))
data = mujoco.MjData(model)
np.set_printoptions(precision=3, suppress=True)

print("fresh MjData  :", data.sensor("tip_acc").data)       # nothing computed yet
mujoco.mj_forward(model, data)                                 # compute everything at t = 0
print("after forward :", data.sensor("tip_acc").data)       # at rest: +g, pointing up

for _ in range(500):                                           # let the box settle for 1 s
    mujoco.mj_step(model, data)
print("touch on box  :", data.sensor("box_touch").data, " (m*g =", 2 * 9.81, ")")
print("laser height  :", data.sensor("laser_dist").data)

# sensordata is computed INSIDE mj_step, before the state is advanced:
print(f"data.time = {data.time:.3f}, clock sensor = {data.sensor('time').data[0]:.3f}")
mujoco.mj_forward(model, data)                                 # recompute at the current state
print(f"after mj_forward, clock sensor = {data.sensor('time').data[0]:.3f}")
