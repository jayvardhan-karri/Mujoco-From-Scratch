"""Lesson 17.2 all in one: a drone "cockpit" in the classic passive viewer.

  left column  onboard FPV and downward cameras (set_images over the left panel)
  top left     HUD text (set_texts)          bottom right  live altitude plot (set_figures)
  3D           planned path, fading trail, target, velocity arrow (user_scn)
Keys: Space pause, Up/Down path +-0.25 m, Delete reset, 6/7/8/9 orbit/tracking/fpv/chase camera.
Run:  python drone_cockpit.py [--seconds 60] [--speed 1.0]
"""
import argparse
import collections
import queue
import time

import mujoco
import mujoco.viewer
import numpy as np

import dronescene as ds

FONT, GRID, GEOM = mujoco.mjtFontScale, mujoco.mjtGridPos, mujoco.mjtGeom
FRAME, MAX_CATCH_UP = 1 / 60, 0.1
KEYMAP = {32: "pause", 265: "up", 264: "down", 261: "reset",
          54: "orbit", 55: "tracking", 56: "fpv", 57: "chase"}
actions = queue.SimpleQueue()


def add_geom(scn, kind, size, pos, rgba, a=None, b=None, width=0.0):
    """Append one marker; with a and b it becomes a line/arrow from a to b."""
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, kind, size, pos, np.eye(3).flatten(), rgba)
    if a is not None:
        mujoco.mjv_connector(g, kind, width, a, b)
    scn.ngeom += 1


def place_camera(cam, mode, t, model, data, quad):
    if mode == "orbit":
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = 0.9 * cam.lookat + 0.1 * data.xpos[quad]
        cam.distance, cam.elevation, cam.azimuth = 6.0, -25.0, 15.0 * t
    elif mode == "tracking":
        cam.type, cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, quad
    else:
        cam.type, cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, model.camera(mode).id


parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=60.0)
parser.add_argument("--speed", type=float, default=1.0)
args = parser.parse_args()

model, data = ds.load_world()
pilot = ds.Autopilot(model)
quad = model.body("quad").id
plan = [ds.eight(t)[0] for t in np.linspace(3, 15, 121)]
trail = collections.deque(maxlen=120)
no_props = mujoco.MjvOption()
no_props.geomgroup[1] = False
fig = mujoco.MjvFigure()
mujoco.mjv_defaultFigure(fig)
fig.title, fig.xlabel, fig.yformat = "altitude [m]", "time [s]", "%.1f"
fig.linename[0], fig.linename[1] = "drone", "target"
fig.figurergba[:] = [0.05, 0.05, 0.08, 0.6]
fig.range[1] = [1.0, 2.0]
history, renderer = collections.deque(maxlen=250), None
paused, cam_mode, frames = False, "tracking", 0

with mujoco.viewer.launch_passive(model, data, show_right_ui=False,
                                  key_callback=lambda k: actions.put(KEYMAP.get(k))) as viewer:
    with viewer.lock():
        viewer.cam.distance, viewer.cam.elevation = 4.0, -20.0
    start = wall_start = time.perf_counter()
    sim_start = data.time
    while viewer.is_running() and time.perf_counter() - start < args.seconds:
        frame_start = time.perf_counter()
        # 1. keys -> actions (queued by the viewer thread)
        while not actions.empty():
            action = actions.get()
            if action == "pause":
                paused = not paused
            elif action in ("up", "down"):
                pilot.offset[2] += 0.25 if action == "up" else -0.25
            elif action == "reset":
                mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
                pilot, sim_start, start = ds.Autopilot(model), 0.0, frame_start
                trail.clear()
                history.clear()
            elif action is not None:
                cam_mode = action
        # 2. physics, paced to the wall clock
        sim_target = sim_start + args.speed * (frame_start - start)
        if paused or sim_target - data.time > MAX_CATCH_UP:
            sim_start -= sim_target - data.time - (0 if paused else MAX_CATCH_UP)
            sim_target = data.time + (0 if paused else MAX_CATCH_UP)
        while data.time < sim_target:
            pilot.step(model, data)
            if round(data.time / 0.004) % 12 == 0:
                trail.append(data.xpos[quad].copy())
        s = ds.ql.read_state(data)
        history.append((data.time, s["pos"][2], pilot.target[2]))
        # 3. camera (shared with the viewer thread -> lock)
        with viewer.lock():
            place_camera(viewer.cam, cam_mode, data.time, model, data, quad)
        # 4. 3D markers
        scn = viewer.user_scn
        scn.ngeom = 0
        for a, b in zip(plan[:-1], plan[1:]):
            add_geom(scn, GEOM.mjGEOM_LINE, np.zeros(3), np.zeros(3), [1, 1, 1, 0.35], a, b, 2)
        pts = list(trail)
        for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
            add_geom(scn, GEOM.mjGEOM_LINE, np.zeros(3), np.zeros(3), [1, 0.8, 0.1, (i + 1) / len(pts)], a, b, 4)
        add_geom(scn, GEOM.mjGEOM_SPHERE, [0.06, 0, 0], pilot.target, [0.2, 1, 0.3, 0.5])
        add_geom(scn, GEOM.mjGEOM_ARROW, np.zeros(3), np.zeros(3), [0.2, 0.6, 1, 1],
                 s["pos"], s["pos"] + 0.5 * s["vel"], 0.012)
        # 5. 2D overlays, refreshed every other frame (30 Hz)
        if frames % 2 == 0:
            err = np.linalg.norm(s["pos"] - pilot.target)
            viewer.set_texts([
                (FONT.mjFONTSCALE_150, GRID.mjGRID_TOPLEFT, "time\naltitude\nspeed\nerror\ncamera",
                 f"{data.time:.1f} s{' (paused)' if paused else ''}\n{s['pos'][2]:.2f} m\n"
                 f"{np.linalg.norm(s['vel']):.2f} m/s\n{100 * err:.1f} cm\n{cam_mode}"),
                (FONT.mjFONTSCALE_100, GRID.mjGRID_BOTTOMLEFT,
                 "Space pause  Up/Down altitude  Del reset  6-9 camera", None)])
            t, z, zt = np.array(history).T
            for line, y in enumerate([z, zt]):
                fig.linepnt[line] = len(t)
                fig.linedata[line][0:2 * len(t):2] = t
                fig.linedata[line][1:2 * len(t):2] = y
            fig.range[0] = [t[0], t[0] + 250 * FRAME * args.speed]
            vp = viewer.viewport
            panel_w, win_w, win_h = (vp.left, vp.left + vp.width, vp.height) if vp else (400, 1600, 900)
            viewer.set_figures((mujoco.MjrRect(win_w - 650, 70, 640, 420), fig))
            if panel_w > 0:                        # camera column over the left panel
                cam_h = panel_w * 9 // 16
                if renderer is None or renderer.width != panel_w:
                    renderer = mujoco.Renderer(model, height=cam_h, width=panel_w)
                column = np.full((win_h, panel_w, 3), 30, np.uint8)
                for row, cam in enumerate(["fpv", "down"]):
                    renderer.update_scene(data, camera=cam, scene_option=no_props)
                    column[row * (cam_h + 8):row * (cam_h + 8) + cam_h] = renderer.render()
                viewer.set_images((mujoco.MjrRect(0, 0, panel_w, win_h), column))
        viewer.sync()
        frames += 1
        time.sleep(max(0.0, FRAME - (time.perf_counter() - frame_start)))
    wall = time.perf_counter() - wall_start
    if renderer is not None:
        renderer.close()
ds.wait_for_viewer()
print(f"{frames} frames in {wall:.1f} s ({frames / wall:.0f} per second), sim time {data.time:.1f} s")
