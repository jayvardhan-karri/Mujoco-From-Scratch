# check_site: skip   (opens a MuJoCo Studio window; run it with --seconds 10)
"""Lesson 17.6: a minimal Studio viewport - no Studio UI, only our own ViewerPlugin.

The drone flies its waypoint loop. A follow camera chases it; drag or scroll with
the mouse to look around yourself (that switches the follow camera off); F switches
it on and off. Waypoints and the drone's trail are drawn with extra_geoms.
"""
import argparse
import time

import mujoco
from mujoco.studio import launch_native, messages, plugin, ux, viewer_protocol
from mujoco.studio.app import inputs
from mujoco.studio.dear_imgui import dear_imgui as imgui

import studio_mission as sm
import studio_overlay as so


class DroneView(plugin.ViewerPlugin):
    """Runs on the viewer thread: camera and 3D markers, from the newest frame in `slot`."""

    def __init__(self, slot):
        self.slot = slot
        self.follow, self.pose_set = True, None
        self.chase = so.FollowCamera()
        self.perturb = mujoco.MjvPerturb()   # our own: the mouse can never push the drone
        self.ux_state = ux.UxState()
        self.frame_shown = None

    @messages.handler
    def on_update(self, _: messages.UpdateEvent) -> None:
        v, frame = self.viewer, self.slot.get()
        if frame is None:
            return
        if not imgui.GetIO().WantCaptureKeyboard and imgui.IsKeyPressed(imgui.Key.F, False):
            self.follow = not self.follow
        inputs.handle_mouse_events(v.model, v.data, v.camera, v.vis_options, self.perturb,
                                   self.ux_state, move_camera=v.client_camera is None)
        if self.follow and self.pose_set is not None and so.camera_pose(v.camera) != self.pose_set:
            self.follow = False                     # the user moved the view: hand it over
        if self.follow:
            self.chase.update(v.camera, frame.pos, frame.yaw)
        self.pose_set = so.camera_pose(v.camera)
        if frame is not self.frame_shown:          # rebuild markers only for a new frame
            v.extra_geoms[:] = so.marker_geoms(frame)
            self.frame_shown = frame

def main(view_class=DroneView):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0, help="close after N seconds (0: never)")
    args = ap.parse_args()
    model, data = sm.load_quadrotor()
    mission, trail, slot, pacer = sm.Mission(model, data), so.Trail(), so.SharedSlot(), sm.Pacer()
    config = viewer_protocol.ViewerConfig(title="Minimal viewport", width=1280, height=720,
                                          gfx="opengl_headless")   # see lesson 17.5
    start = time.perf_counter()
    with launch_native.launch(config, plugins=[view_class(slot)]) as handle:
        while handle.is_running():
            if args.seconds and time.perf_counter() - start > args.seconds:
                break
            mission.advance(1 / 60)                   # physics + controller, one frame's worth
            trail.add(data.qpos[:3])
            slot.put(so.make_frame(mission, trail))   # hand the overlay data to the viewer
            pacer.wait(data.time)                     # real time
            model, data = handle.sync(model, data)    # send the state; always rebind
    print(f"closed after {time.perf_counter() - start:.1f} s of wall time, "
          f"{data.time:.1f} s simulated, {mission.lap} laps")


if __name__ == "__main__":
    main()
