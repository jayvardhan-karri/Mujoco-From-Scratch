# check_site: skip   (opens a MuJoCo Studio window; run it with --seconds 10)
"""Lesson 17.7: the two colour mistakes, side by side, in Studio's light or dark theme.

    .venv\\Scripts\\python.exe examples\\ch17\\studio_theme_check.py --theme light
    .venv\\Scripts\\python.exe examples\\ch17\\studio_theme_check.py --theme dark
"""
import argparse
import time

from mujoco.studio import launch_native, messages, plugin, ux, viewer_protocol
from mujoco.studio.dear_imgui import dear_imgui as imgui

import studio_mission as sm

WF = imgui.WindowFlags
PANEL = int(WF.NoDecoration) | int(WF.AlwaysAutoResize) | int(WF.NoSavedSettings) | int(WF.NoMove)
LIGHT_GREY = imgui.Vec4(0.85, 0.87, 0.90, 1.0)       # looks great... on a dark panel
DARK_BG = imgui.Vec4(0.06, 0.08, 0.11, 0.85)
WHITE = imgui.Vec4(0.95, 0.96, 0.97, 1.0)
DARK_FRAME = imgui.Vec4(0.22, 0.25, 0.30, 1.0)
CYAN = imgui.Vec4(0.15, 0.75, 0.90, 1.0)


class ThemeCheck(plugin.ViewerPlugin):
    def __init__(self, theme, scale):
        self.theme, self.s = theme, scale

    def panel(self, x, title):
        imgui.SetNextWindowPos(imgui.Vec2(x * self.s, 16 * self.s))
        imgui.Begin(f"##{title}", None, PANEL)
        imgui.TextUnformatted(title)
        imgui.Separator()
        imgui.TextColored(LIGHT_GREY, "battery   87 %")
        imgui.TextColored(LIGHT_GREY, "altitude  2.12 m")
        imgui.ProgressBar(0.87, imgui.Vec2(190 * self.s, 0))
        imgui.End()

    @messages.handler
    def on_build_gui(self, _: messages.BuildGuiEvent) -> None:
        ux.setup_theme(self.theme)                  # what Studio's theme menu does
        imgui.GetStyle().FontScaleMain = self.s
        self.panel(16, "1: hard-coded text colour")
        imgui.PushStyleColor(int(imgui.Col.WindowBg), DARK_BG)
        imgui.PushStyleColor(int(imgui.Col.Text), WHITE)
        self.panel(248, "2: own WindowBg + Text")
        imgui.PushStyleColor(int(imgui.Col.FrameBg), DARK_FRAME)
        imgui.PushStyleColor(int(imgui.Col.PlotHistogram), CYAN)
        self.panel(480, "3: + FrameBg + PlotHistogram")
        imgui.SetNextWindowBgAlpha(0.15)            # replaces the 0.85 alpha of DARK_BG
        self.panel(712, "4: + SetNextWindowBgAlpha")
        imgui.PopStyleColor(4)


ap = argparse.ArgumentParser()
ap.add_argument("--theme", choices=["light", "dark"], default="light")
ap.add_argument("--seconds", type=float, default=0, help="close after N seconds (0: never)")
ap.add_argument("--ui-scale", type=float, default=1.0)
args = ap.parse_args()
theme = ux.GuiTheme.LIGHT if args.theme == "light" else ux.GuiTheme.DARK
model, data = sm.load_quadrotor()
config = viewer_protocol.ViewerConfig(title=f"Theme check ({args.theme})", width=950, height=150,
                                      gfx="opengl_headless")
start = time.perf_counter()
with launch_native.launch(config, plugins=[ThemeCheck(theme, args.ui_scale)]) as handle:
    while handle.is_running() and not (args.seconds and time.perf_counter() - start > args.seconds):
        model, data = handle.sync(model, data)      # a still scene: no stepping
        time.sleep(1 / 60)
