"""studio_mission.py - the simulation side used by lessons 17.5-17.9.

The chapter-11 quadrotor flies the waypoints of lesson 11.5 in a loop, with the
chapter-11 FlightController, plus a (deliberately tiny) battery model and a
real-time pacer. No viewer code in here, so it runs anywhere:
    .venv\\Scripts\\python.exe examples\\ch17\\studio_mission.py
"""
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch11"))
import quadlib as ql  # noqa: E402  (the chapter-11 drone toolbox)

WAYPOINTS = np.array([[0, 0, 1.5], [4, 0, 1.5], [4, 4, 2.5], [0, 4, 2.5], [0, 0, 1.0]])
RHO, DISC_AREA, MERIT = 1.225, np.pi * 0.1**2, 0.6   # air density, rotor disc area, figure of merit


def load_quadrotor():
    """quadrotor.xml from chapter 11, hovering at 1 m (keyframe "hover")."""
    return ql.load_quadrotor()


def rotor_power(thrust):
    """Electrical power [W] per rotor from momentum theory: P = T^1.5 / sqrt(2 rho A) / FM."""
    return np.clip(thrust, 0, None) ** 1.5 / np.sqrt(2 * RHO * DISC_AREA) / MERIT


class Mission:
    """Fly WAYPOINTS in a loop. control() sets data.ctrl; step() also advances physics."""

    def __init__(self, model, data, waypoints=WAYPOINTS, radius=0.3, battery_wh=2.0, dt=0.004):
        self.model, self.data, self.dt = model, data, dt
        self.ctrl = ql.FlightController(model, dt=dt)
        self.n_sub = round(dt / model.opt.timestep)       # physics steps per control step
        self.waypoints, self.radius = np.asarray(waypoints, float), radius
        self.index, self.lap, self.yaw_ref = 0, 0, 0.0
        self.capacity, self.energy = battery_wh * 3600.0, 0.0   # [J]
        self._goal = -1.0

    @property
    def target(self):
        return self.waypoints[self.index]

    @property
    def battery(self):
        """Remaining charge in percent."""
        return max(0.0, 100.0 * (1.0 - self.energy / self.capacity))

    def control(self):
        """One control update (every dt). Returns a message when a waypoint is reached."""
        s, event = ql.read_state(self.data), None
        if np.linalg.norm(self.target - s["pos"]) < self.radius:
            event = f"t = {self.data.time:5.2f} s  reached waypoint {self.index} {self.target}"
            self.index = (self.index + 1) % len(self.waypoints)
            self.lap += self.index == 0
            step = self.target - s["pos"]
            if np.linalg.norm(step[:2]) > 0.5:                  # face the direction of travel
                self.yaw_ref = np.arctan2(step[1], step[0])
        self.data.ctrl[:] = self.ctrl.update(s, self.target, yaw_ref=self.yaw_ref)
        self.energy += rotor_power(self.data.actuator_force).sum() * self.dt
        return event

    def step(self):
        """control() plus the physics steps of one control period."""
        event = self.control()
        mujoco.mj_step(self.model, self.data, self.n_sub)
        return event

    def advance(self, duration):
        """Fly for `duration` seconds of simulated time; returns the waypoint messages."""
        if abs(self._goal - self.data.time) > 0.1:    # first call, or the state was reset
            self._goal = self.data.time
        self._goal += duration                         # a running goal: no drift from rounding
        events = []
        while self.data.time < self._goal - 1e-9:
            event = self.step()
            if event:
                events.append(event)
        return events

    def status(self):
        s = ql.read_state(self.data)
        return {"t": self.data.time, "pos": s["pos"], "speed": float(np.linalg.norm(s["vel"])),
                "yaw": float(ql.yaw_from_quat(s["quat"])), "battery": self.battery,
                "index": self.index, "lap": self.lap}


class Pacer:
    """Keeps simulated time in step with the wall clock (times `speed`)."""

    def __init__(self, speed=1.0, max_lag=0.25):
        self.speed, self.max_lag, self._start = speed, max_lag, None

    def wait(self, sim_time):
        now = time.perf_counter()
        if self._start is None:
            self._start = (now, sim_time)
            return
        ahead = (sim_time - self._start[1]) / self.speed - (now - self._start[0])
        if ahead > 0:
            time.sleep(ahead)                  # simulation is ahead: wait for the clock
        elif ahead < -self.max_lag:
            self._start = (now, sim_time)      # far behind (slow PC, breakpoint): don't race to catch up


if __name__ == "__main__":
    model, data = load_quadrotor()
    mission = Mission(model, data)
    for line in mission.advance(10.0):
        print(line)
    st = mission.status()
    print(f"after {st['t']:.1f} s: altitude {st['pos'][2]:.2f} m, speed {st['speed']:.2f} m/s, "
          f"battery {st['battery']:.1f} %, next waypoint {st['index']}, lap {st['lap']}")
    pacer, t0 = Pacer(speed=2.0), time.perf_counter()
    for _ in range(30):                        # 30 frames of 1/60 s at 2x real time
        mission.advance(1 / 60)
        pacer.wait(data.time)
    print(f"paced 0.5 s of flight at 2x real time in {time.perf_counter() - t0:.2f} s of wall time")
