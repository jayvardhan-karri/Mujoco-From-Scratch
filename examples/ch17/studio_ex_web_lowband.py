# check_site: skip   (starts a web server; open the printed URL, or run it with --seconds 30)
"""Lesson 17.8 exercise: studio_web.py with a cheaper camera feed for slow links.

    .venv\\Scripts\\python.exe examples\\ch17\\studio_ex_web_lowband.py --camera-hz 4 --camera-width 160
"""
import argparse
import time

import mujoco
from mujoco.studio import launch_web, viewer_protocol

import studio_mission as sm
import studio_overlay as so
from studio_panels import DronePanels

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0: Ctrl+C)")
ap.add_argument("--port", type=int, default=0, help="0: first free port from 8080")
ap.add_argument("--no-camera", action="store_true", help="no onboard camera (no OpenGL needed)")
ap.add_argument("--camera-hz", type=float, default=10.0, help="camera images per second")
ap.add_argument("--camera-width", type=int, default=320, help="image width; height = 9/16 of it")
args = ap.parse_args()

model, data = sm.load_quadrotor()
mission, trail, slot, pacer = sm.Mission(model, data), so.Trail(), so.SharedSlot(), sm.Pacer()
w, h = args.camera_width, args.camera_width * 9 // 16
camera = None if args.no_camera else mujoco.Renderer(model, height=h, width=w)
image, image_id, next_image = None, 0, 0.0
config = viewer_protocol.ViewerConfig(title="Drone dashboard", gfx="web", private=True,
                                      http_port=args.port)
start = time.perf_counter()
try:
    with launch_web.launch(config, plugins=[DronePanels(slot)]) as handle:
        while handle.is_running():
            if args.seconds and time.perf_counter() - start > args.seconds:
                break
            mission.advance(1 / 60)
            trail.add(data.qpos[:3])
            if camera is not None and data.time >= next_image:
                camera.update_scene(data, camera="fpv")
                image, image_id = camera.render(), image_id + 1
                next_image = data.time + 1 / args.camera_hz
            slot.put(so.make_frame(mission, trail, image, image_id))
            pacer.wait(data.time)
            model, data = handle.sync(model, data)
except KeyboardInterrupt:
    pass                                   # Ctrl+C is the normal way to stop a server
print(f"stopped after {time.perf_counter() - start:.1f} s, {mission.lap} laps flown")
