# check_site: skip   (opens a MuJoCo Studio window; run it with --seconds 10)
"""Lesson 17.7 exercise: a third panel, anchored bottom-centre, with the distance to the
current waypoint (as a progress bar) and the viewer's frame rate."""
import numpy as np
from mujoco.studio import messages
from mujoco.studio.dear_imgui import dear_imgui as imgui

import studio_panels as sp


class PanelsWithLeg(sp.DronePanels):
    leg_start = None                                   # where the current leg began

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        super().on_build_gui(event)                    # status panel + camera feed
        f = self.slot.get()
        if f is None or not self.show:
            return
        if self.leg_start is None or self.leg_start[0] != f.index:
            self.leg_start = (f.index, f.pos.copy())   # a new waypoint: a new leg
        target = f.waypoints[f.index]
        left = np.linalg.norm(target - f.pos)
        total = max(np.linalg.norm(target - self.leg_start[1]), left, 1e-6)
        io = imgui.GetIO()
        for colour, value in sp.HUD_STYLE:
            imgui.PushStyleColor(int(colour), value)
        imgui.SetNextWindowPos(imgui.Vec2(io.DisplaySize.x / 2, io.DisplaySize.y - 16 * self.s),
                               0, imgui.Vec2(0.5, 1.0))   # pivot (0.5, 1): bottom-centre
        imgui.Begin("##leg", None, sp.PANEL)
        imgui.ProgressBar(1 - left / total, imgui.Vec2(360 * self.s, 0), f"{left:.1f} m to waypoint {f.index}")
        imgui.TextColored(sp.MUTED, f"viewer {io.Framerate:.0f} frames/s")
        imgui.End()
        imgui.PopStyleColor(len(sp.HUD_STYLE))


if __name__ == "__main__":
    sp.main(PanelsWithLeg)
