"""Chapter 17 summary, exercise 1: return home and land when the battery runs low.

    python dashboard_ex_return_home.py                    # no window: prints what happens
    python dashboard_ex_return_home.py --viewer studio    # watch it, about a minute (classic, studio, studio-web)
"""
import argparse

import numpy as np

import dashboard
import studio_mission as sm
from dashboard_backends import KINDS, make_backend

HOME, PAD = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0])


class ReturnHome(sm.Mission):
    """Fly the waypoint loop until the battery drops below `reserve` %, then go home and land."""

    def __init__(self, model, data, reserve=25.0, **kw):
        super().__init__(model, data, **kw)
        self.reserve, self.phase = reserve, "mission"

    @property
    def target(self):
        if self.phase == "mission":
            return self.waypoints[self.index]
        return HOME if self.phase == "return" else PAD

    def control(self):
        if self.phase == "mission":
            if self.battery >= self.reserve:
                return super().control()                  # the normal waypoint logic
            self.phase = "return"
            message = f"t = {self.data.time:5.2f} s  battery {self.battery:.0f} %: returning home"
        else:
            message = None
        s = sm.ql.read_state(self.data)
        if self.phase == "return" and np.linalg.norm(HOME - s["pos"]) < 0.2:
            self.phase, message = "landing", f"t = {self.data.time:5.2f} s  over the pad: landing"
        if self.phase == "landing" and s["pos"][2] < 0.08 and np.linalg.norm(s["vel"]) < 0.05:
            self.phase, message = "landed", f"t = {self.data.time:5.2f} s  landed, motors off"
        if self.phase == "landed":
            self.data.ctrl[:] = 0.0
            return message
        self.data.ctrl[:] = self.ctrl.update(s, self.target, yaw_ref=self.yaw_ref)
        self.energy += sm.rotor_power(self.data.actuator_force).sum() * self.dt
        return message


ap = argparse.ArgumentParser()
ap.add_argument("--viewer", choices=KINDS, default=None)
ap.add_argument("--seconds", type=float, default=63, help="with --viewer: close after N s")
args = ap.parse_args()
model, data = sm.load_quadrotor()
if args.viewer:                                           # watch it in real time
    view = make_backend(args.viewer, model, data)
    try:
        dashboard.run(view, model, data, seconds=args.seconds, mission_class=ReturnHome)
    finally:
        view.close()
else:                                                     # no window: fly until landed
    mission = ReturnHome(model, data)
    while mission.phase != "landed" and data.time < 300:
        for message in mission.advance(1 / 60):
            if "reached" not in message:                  # skip the waypoint messages
                print(message)
    print(f"{mission.lap} laps flown, battery {mission.battery:.1f} %, "
          f"drone at {data.qpos[:3].round(2)}")
