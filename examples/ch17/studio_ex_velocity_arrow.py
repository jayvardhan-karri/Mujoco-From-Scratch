# check_site: skip   (opens a MuJoCo Studio window; run it with --seconds 10)
"""Lesson 17.6 exercise: DroneView plus an arrow from the drone to where it will be in 0.5 s.

The velocity is in mjData, so the plugin reads the viewer's own copy
(self.viewer.data) instead of asking the simulation thread for it.
"""
import mujoco
import numpy as np
from mujoco.studio import messages

import studio_minimal_viewport as mv

YELLOW = np.array([1.0, 0.85, 0.1, 1.0], np.float32)


class DroneViewWithArrow(mv.DroneView):
    arrow = None

    @messages.handler
    def on_update(self, event: messages.UpdateEvent) -> None:
        geoms = self.viewer.extra_geoms
        if self.arrow in geoms:                  # markers are only rebuilt for a new frame,
            geoms.remove(self.arrow)             # so remove last frame's arrow ourselves
        super().on_update(event)                 # camera + markers of lesson 17.6
        d = self.viewer.data
        start, vel = d.qpos[:3].copy(), d.qvel[:3].copy()   # free joint: world-frame velocity
        self.arrow = mujoco.MjvGeom()
        mujoco.mjv_initGeom(self.arrow, int(mujoco.mjtGeom.mjGEOM_ARROW), np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), YELLOW)
        mujoco.mjv_connector(self.arrow, int(mujoco.mjtGeom.mjGEOM_ARROW), 0.02,
                             start, start + 0.5 * vel)
        geoms.append(self.arrow)


if __name__ == "__main__":
    mv.main(DroneViewWithArrow)
