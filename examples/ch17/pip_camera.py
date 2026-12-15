"""Picture-in-picture: the drone's onboard FPV camera, rendered offscreen, in a corner of the window.

In mujoco 4.1 a set_images() picture over the 3D view is only visible in frames that also draw
a text box, a figure or a side panel (lesson 17.2), so the inset gets a caption with set_texts().
Run:  python pip_camera.py [--seconds 25]
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import dronescene as ds

H, W = 270, 480                                  # inset size in window pixels

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=25.0)
args = parser.parse_args()

model, data = ds.load_world()
pilot = ds.Autopilot(model)
no_props = mujoco.MjvOption()
no_props.geomgroup[1] = False                    # hide our own propellers in the FPV view
render_ms = []

with mujoco.Renderer(model, height=H, width=W) as fpv, \
        mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("quad").id
        viewer.cam.distance, viewer.cam.elevation = 5.0, -25.0
    # Without at least one text box (or figure, or panel) the inset would be hidden by the scene.
    viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "inset", "onboard FPV camera"))
    start = time.time()
    while viewer.is_running() and time.time() - start < args.seconds:
        tic = time.time()
        pilot.step(model, data)
        if round(data.time / 0.004) % 10 == 0:   # refresh the inset at 25 Hz
            t0 = time.perf_counter()
            fpv.update_scene(data, camera="fpv", scene_option=no_props)
            rgb = fpv.render()                   # (H, W, 3) uint8, row 0 = top
            render_ms.append(1000 * (time.perf_counter() - t0))
            vp = viewer.viewport                 # the 3D area (None when headless)
            win_w, win_h = (vp.width, vp.height) if vp is not None else (1200, 800)
            # MjrRect(left, bottom, width, height): pixels, origin at the BOTTOM-left
            viewer.set_images((mujoco.MjrRect(win_w - W - 10, win_h - H - 10, W, H), rgb))
        viewer.sync()
        time.sleep(max(0.0, 0.004 - (time.time() - tic)))
ds.wait_for_viewer()
print(f"{len(render_ms)} inset frames, {np.mean(render_ms):.1f} ms each")
