"""Pace a simulation to wall-clock time: physics at 500 Hz, frames at ~60 Hz.

No window here, so we can print timing statistics. The "draw" step is faked
with a sleep that pretends drawing one frame costs `draw_cost` seconds.
"""
import time
from pathlib import Path

import mujoco

XML_PATH = Path(__file__).parent / "demo_scene.xml"
model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

FRAME_DT = 1 / 60   # we want to show about 60 frames per wall-clock second


def run(duration, speed=1.0, draw_cost=0.002):
    mujoco.mj_resetData(model, data)
    # Sim time to advance per frame: speed > 1 means more physics per frame.
    steps_per_frame = max(1, round(speed * FRAME_DT / model.opt.timestep))
    wall_start, sim_start = time.perf_counter(), data.time
    frames = late_frames = 0
    while data.time - sim_start < duration:
        for _ in range(steps_per_frame):
            mujoco.mj_step(model, data)
        time.sleep(draw_cost)                 # stand-in for viewer.sync()
        frames += 1

        # When *should* this moment of sim time be on screen?
        target = wall_start + (data.time - sim_start) / speed
        wait = target - time.perf_counter()
        if wait > 0:
            time.sleep(wait)                  # early: wait for the wall clock
        else:
            late_frames += 1                  # late: the PC can't keep up
    wall = time.perf_counter() - wall_start
    sim = data.time - sim_start
    print(f"speed {speed:<4} draw {draw_cost * 1000:2.0f} ms, {steps_per_frame:2d} steps/frame: "
          f"sim {sim:.2f} s in {wall:.2f} s wall -> factor {sim / wall:.2f}, "
          f"{frames / wall:.0f} fps, late frames {late_frames}/{frames}")


run(2.0)                    # real time
run(1.0, speed=0.25)        # slow motion: 1 s of sim takes 4 s
run(4.0, speed=4.0)         # fast forward: 4 s of sim in 1 s
run(2.0, draw_cost=0.030)   # a "slow PC": every frame costs 30 ms to draw
