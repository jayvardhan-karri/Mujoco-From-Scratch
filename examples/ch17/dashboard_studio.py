"""dashboard_studio.py - lesson 17.9: the Studio backend (native window or browser).

All the drawing lives in the DronePanels plugin of lesson 17.7; this class only
starts Studio and passes frames to the plugin through a SharedSlot.
"""
from mujoco.studio import launch_native, launch_web, viewer_protocol

import studio_overlay as so
from studio_panels import DronePanels


class StudioDashboard:
    def __init__(self, model, data, title, web=False):
        self.slot = so.SharedSlot()
        config = viewer_protocol.ViewerConfig(
            title=title, width=1280, height=720, private=True,      # private: web on localhost only
            gfx="web" if web else "opengl_headless")                # see lesson 17.5
        launcher = launch_web if web else launch_native
        self.handle = launcher.launch(config, plugins=[DronePanels(self.slot)])

    def alive(self):
        return self.handle.is_running()

    def show(self, frame):
        self.slot.put(frame)                   # the viewer thread picks it up at its next frame

    def sync(self, model, data):
        return self.handle.sync(model, data)   # may return new objects: the caller rebinds

    def close(self):
        self.handle.close()
