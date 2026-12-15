# check_site: skip   (opens a viewer window; run it with --seconds 20)
"""Lesson 17.9 project: one drone dashboard, three viewers.

    .venv\\Scripts\\python.exe examples\\ch17\\dashboard.py --viewer classic
    .venv\\Scripts\\python.exe examples\\ch17\\dashboard.py --viewer studio
    .venv\\Scripts\\python.exe examples\\ch17\\dashboard.py --viewer studio-web

The chapter-11 quadrotor flies its waypoint loop (studio_mission.py) in real
time; the overlay data travels to the viewer as studio_overlay.OverlayFrame.
"""
import argparse
import time

import mujoco

import studio_mission as sm
import studio_overlay as so
from dashboard_backends import KINDS, make_backend


def run(view, model, data, seconds=0.0, speed=1.0, camera_hz=10.0, mission_class=sm.Mission):
    """The simulation loop. Knows nothing about the viewer except the 4 methods."""
    mission, trail, pacer = mission_class(model, data), so.Trail(), sm.Pacer(speed)
    camera = mujoco.Renderer(model, height=180, width=320)
    image, image_id, next_image = None, 0, 0.0
    start = time.perf_counter()
    while view.alive() and not (seconds and time.perf_counter() - start > seconds):
        for message in mission.advance(1 / 60):               # physics + controller
            print(message)
        trail.add(data.qpos[:3])
        if data.time >= next_image:                           # onboard camera at camera_hz
            camera.update_scene(data, camera="fpv")
            image, image_id, next_image = camera.render(), image_id + 1, data.time + 1 / camera_hz
        view.show(so.make_frame(mission, trail, image, image_id))
        pacer.wait(data.time)                                 # real time (times speed)
        model, data = view.sync(model, data)
    camera.close()
    return mission


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--viewer", choices=KINDS, default="studio")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N s (0: when closed)")
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time")
    args = ap.parse_args(argv)
    model, data = sm.load_quadrotor()
    view = make_backend(args.viewer, model, data, title=f"Drone dashboard ({args.viewer})")
    try:
        mission = run(view, model, data, args.seconds, args.speed)
    except KeyboardInterrupt:
        mission = None                                        # Ctrl+C stops studio-web
    finally:
        view.close()
    if mission is not None:
        print(f"done: {mission.data.time:.1f} s flown, {mission.lap} laps, "
              f"battery {mission.battery:.0f} %")


if __name__ == "__main__":
    main()
