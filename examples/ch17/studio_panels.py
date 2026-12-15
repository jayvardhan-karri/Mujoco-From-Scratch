# check_site: skip   (opens a MuJoCo Studio window; run it with --seconds 10)
"""Lesson 17.7: Dear ImGui panels on top of the minimal viewport of lesson 17.6.

Top left: a status panel (battery and mission progress bars, a table of values).
Top right: the drone's onboard camera, rendered on the simulation thread with
mujoco.Renderer and shown as an ImGui texture. Keys: F follow camera, H hide panels.
"""
import argparse
import time

import mujoco
from mujoco.studio import launch_native, messages, viewer_protocol
from mujoco.studio.dear_imgui import dear_imgui as imgui

import studio_mission as sm
import studio_overlay as so
from studio_minimal_viewport import DroneView

WF = imgui.WindowFlags
PANEL = (int(WF.NoDecoration) | int(WF.AlwaysAutoResize) | int(WF.NoSavedSettings)
         | int(WF.NoMove) | int(WF.NoFocusOnAppearing) | int(WF.NoNav))
HUD_STYLE = [(imgui.Col.WindowBg, imgui.Vec4(0.06, 0.08, 0.11, 0.80)),   # our own colours,
             (imgui.Col.Text, imgui.Vec4(0.95, 0.96, 0.97, 1.00)),       # whatever Studio's theme
             (imgui.Col.FrameBg, imgui.Vec4(0.22, 0.25, 0.30, 1.00)),
             (imgui.Col.PlotHistogram, imgui.Vec4(0.15, 0.75, 0.90, 1.00))]
MUTED = imgui.Vec4(0.65, 0.70, 0.76, 1.0)
LOW = imgui.Vec4(0.95, 0.30, 0.25, 1.0)


class DronePanels(DroneView):
    """DroneView (camera, markers) plus a status panel and a camera feed."""

    def __init__(self, slot, ui_scale=1.0):
        super().__init__(slot)
        self.show, self.s = True, ui_scale     # ui_scale: 2 on a 200 % (high-DPI) screen
        self.texture, self.image_shown, self.image_size = 0, -1, (0, 0)

    @messages.handler
    def on_update(self, event: messages.UpdateEvent) -> None:
        super().on_update(event)                           # follow camera + 3D markers
        if not imgui.GetIO().WantCaptureKeyboard and imgui.IsKeyPressed(imgui.Key.H, False):
            self.show = not self.show
        frame = self.slot.get()
        if frame is not None and frame.image is not None and frame.image_id != self.image_shown:
            h, w = frame.image.shape[:2]                   # upload only when the image is new
            self.texture = self.viewer.upload_image(self.texture, frame.image.tobytes(), w, h, 3)
            self.image_shown, self.image_size = frame.image_id, (w, h)

    @messages.handler
    def on_build_gui(self, _: messages.BuildGuiEvent) -> None:
        frame = self.slot.get()
        if frame is None or not self.show:
            return
        imgui.GetStyle().FontScaleMain = self.s
        for colour, value in HUD_STYLE:
            imgui.PushStyleColor(int(colour), value)
        imgui.SetNextWindowPos(imgui.Vec2(16 * self.s, 16 * self.s))   # pivot (0, 0): top-left corner
        imgui.Begin("##status", None, PANEL)
        imgui.TextUnformatted("Quadrotor waypoint mission")
        imgui.PushStyleColor(int(imgui.Col.PlotHistogram), LOW if frame.battery < 25 else HUD_STYLE[3][1])
        imgui.ProgressBar(frame.battery / 100, imgui.Vec2(280 * self.s, 0), f"battery {frame.battery:.0f} %")
        imgui.PopStyleColor()
        n = len(frame.waypoints)
        imgui.ProgressBar(frame.index / n, imgui.Vec2(280 * self.s, 0),
                          f"lap {frame.lap + 1}: waypoint {frame.index} of {n}")
        if imgui.BeginTable("##values", 2):
            for label, value in so.status_rows(frame):
                imgui.TableNextRow()
                imgui.TableNextColumn()
                imgui.TextColored(MUTED, label)
                imgui.TableNextColumn()
                imgui.TextUnformatted(value)
            imgui.EndTable()
        imgui.TextColored(MUTED, f"F follow camera ({'on' if self.follow else 'off'})   H hide")
        imgui.End()
        if self.texture:
            right = imgui.GetIO().DisplaySize.x - 16 * self.s
            imgui.SetNextWindowPos(imgui.Vec2(right, 16 * self.s), 0, imgui.Vec2(1, 0))  # pivot (1, 0): top-right
            imgui.Begin("##camera", None, PANEL)
            imgui.TextColored(MUTED, "onboard camera (fpv)")
            imgui.Image(self.texture, imgui.Vec2(self.image_size[0] * self.s, self.image_size[1] * self.s))
            imgui.End()
        imgui.PopStyleColor(len(HUD_STYLE))


def main(view_class=DronePanels):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0, help="close after N seconds (0: never)")
    ap.add_argument("--ui-scale", type=float, default=1.0, help="panel size, e.g. 2 on a high-DPI screen")
    args = ap.parse_args()
    model, data = sm.load_quadrotor()
    mission, trail, slot, pacer = sm.Mission(model, data), so.Trail(), so.SharedSlot(), sm.Pacer()
    camera = mujoco.Renderer(model, height=180, width=320)    # onboard camera, sim thread
    image, image_id, next_image = None, 0, 0.0
    config = viewer_protocol.ViewerConfig(title="ImGui panels", width=1280, height=720,
                                          gfx="opengl_headless")   # see lesson 17.5
    start = time.perf_counter()
    with launch_native.launch(config, plugins=[view_class(slot, args.ui_scale)]) as handle:
        while handle.is_running():
            if args.seconds and time.perf_counter() - start > args.seconds:
                break
            mission.advance(1 / 60)
            trail.add(data.qpos[:3])
            if data.time >= next_image:                       # 10 images per second is plenty
                camera.update_scene(data, camera="fpv")
                image, image_id, next_image = camera.render(), image_id + 1, data.time + 0.1
            slot.put(so.make_frame(mission, trail, image, image_id))
            pacer.wait(data.time)
            model, data = handle.sync(model, data)
    camera.close()
    print(f"closed after {time.perf_counter() - start:.1f} s, battery {mission.battery:.0f} %")


if __name__ == "__main__":
    main()
