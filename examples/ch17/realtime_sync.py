"""Real-time pacing around sync(): the physics follows the wall clock, the window gets ~60 frames/s.

Run:  python realtime_sync.py [--seconds 10] [--speed 1.0] [--naive]
--naive uses the "one control step, one sync, sleep 4 ms" loop of the earlier scripts.
"""
import argparse
import time

import mujoco
import mujoco.viewer

import dronescene as ds

FRAME = 1 / 60                                    # wall-clock seconds between syncs
MAX_CATCH_UP = 0.1                                # most sim seconds stepped per frame

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--speed", type=float, default=1.0, help="0.5 = slow motion, 2 = fast")
parser.add_argument("--naive", action="store_true")
args = parser.parse_args()

model, data = ds.load_world()
pilot = ds.Autopilot(model)
syncs, dropped = 0, 0.0

with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
    start = time.perf_counter()
    sim_start = data.time
    while viewer.is_running() and time.perf_counter() - start < args.seconds:
        frame_start = time.perf_counter()
        if args.naive:
            pilot.step(model, data)
        else:
            sim_target = sim_start + args.speed * (frame_start - start)
            behind = sim_target - data.time
            if behind > MAX_CATCH_UP:             # too much work for one frame: give up the rest
                dropped += behind - MAX_CATCH_UP
                sim_start -= behind - MAX_CATCH_UP
                sim_target = data.time + MAX_CATCH_UP
            while data.time < sim_target:         # as many 4 ms control steps as needed
                pilot.step(model, data)
        viewer.sync()
        syncs += 1
        period = 0.004 if args.naive else FRAME
        time.sleep(max(0.0, period - (time.perf_counter() - frame_start)))
    wall = time.perf_counter() - start
ds.wait_for_viewer()
print(f"{'naive' if args.naive else 'paced'}: wall {wall:.2f} s, sim {data.time:.2f} s, "
      f"real-time factor {data.time / wall:.2f}, {syncs / wall:.0f} syncs per second, {dropped:.2f} s skipped")
