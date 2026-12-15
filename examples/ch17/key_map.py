"""A key map for the passive viewer: the callback only queues actions, the loop runs them.

Keys (click the window first):
  Space       pause / resume          Up / Down   move the flight path up / down 0.25 m
  Delete      reset to the hover keyframe
Run:  python key_map.py [--seconds 30]
"""
import argparse
import queue
import threading
import time

import mujoco
import mujoco.viewer

import dronescene as ds

# GLFW key code -> action name. Only keys the viewer itself leaves alone.
KEYMAP = {32: "pause", 265: "up", 264: "down", 261: "reset"}
actions = queue.SimpleQueue()          # thread-safe: the viewer thread puts, we get


def key_callback(keycode):             # runs on the VIEWER's thread
    if keycode in KEYMAP:
        actions.put(KEYMAP[keycode])
        print(f"key {keycode} -> {KEYMAP[keycode]!r} (thread: {threading.current_thread().name})")


parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=30.0)
args = parser.parse_args()

model, data = ds.load_world()
pilot = ds.Autopilot(model)
paused = False
print(f"main loop thread: {threading.current_thread().name}")

with mujoco.viewer.launch_passive(model, data, key_callback=key_callback,
                                  show_left_ui=False, show_right_ui=False) as viewer:
    start = time.time()
    while viewer.is_running() and time.time() - start < args.seconds:
        tic = time.time()
        while not actions.empty():     # apply queued actions between physics steps
            action = actions.get()
            if action == "pause":
                paused = not paused
            elif action in ("up", "down"):
                pilot.offset[2] += 0.25 if action == "up" else -0.25
            elif action == "reset":
                mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
                pilot = ds.Autopilot(model)            # fresh controller state too
            print(f"  t = {data.time:5.2f} s  paused={paused}  offset z = {pilot.offset[2]:+.2f} m")
        if not paused:
            pilot.step(model, data)
        viewer.sync()
        time.sleep(max(0.0, 0.004 - (time.time() - tic)))
ds.wait_for_viewer()
