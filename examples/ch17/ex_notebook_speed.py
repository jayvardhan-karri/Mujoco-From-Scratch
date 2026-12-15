"""Exercise 17.1: how much faster than real time is "notebook style", with and without pictures?"""
import time

import mujoco

import dronescene as ds

SIM_SECONDS = 10.0
for fps in (0, 10, 30):                        # pictures per simulated second (0 = none)
    model, data = ds.load_world()
    ctrl = ds.ql.FlightController(model, dt=0.004)
    frames = 0
    start = time.perf_counter()
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        while data.time < SIM_SECONDS:
            data.ctrl[:] = ctrl.update(ds.ql.read_state(data), [0, 0, 1.5])
            mujoco.mj_step(model, data, 2)
            if fps and frames < data.time * fps:
                renderer.update_scene(data, camera="chase")
                renderer.render()
                frames += 1
    wall = time.perf_counter() - start
    print(f"{fps:2d} pictures/s: {frames:3d} frames, {wall:.2f} s wall, {SIM_SECONDS / wall:5.1f}x real time")
