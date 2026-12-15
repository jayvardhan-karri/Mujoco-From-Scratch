"""Four cameras of the flying drone side by side in one picture. Writes site/img/ch17/camera_grid.png."""
import time

import mediapy

import dronescene as ds
from nbrender import Shots

model, data = ds.load_world()
pilot = ds.Autopilot(model)
while data.time < 7.0:                         # fly a bit so the drone is banking through the eight
    pilot.step(model, data)

with Shots(model, height=240, width=320) as shots:
    t0 = time.perf_counter()
    grid = shots.grid(data, ["fpv", "down", "chase", "side"], cols=2)
    ms = 1000 * (time.perf_counter() - t0)

print(f"t = {data.time:.2f} s, drone at {data.body('quad').xpos.round(2)}")
print(f"grid {grid.shape} {grid.dtype}, 4 renders in {ms:.0f} ms")
mediapy.write_image(ds.IMG / "camera_grid.png", grid)
