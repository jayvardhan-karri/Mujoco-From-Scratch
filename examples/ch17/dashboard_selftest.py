"""Lesson 17.9: test the dashboard's simulation loop without any window.

A fourth backend that only records what it is given: thanks to the small
interface, dashboard.run() cannot tell it from a real viewer.
"""
import dashboard
import studio_mission as sm


class RecordingDashboard:
    def __init__(self, max_syncs):
        self.frames, self.syncs, self.max_syncs = [], 0, max_syncs

    def alive(self):
        return self.syncs < self.max_syncs

    def show(self, frame):
        self.frames.append(frame)

    def sync(self, model, data):
        self.syncs += 1
        return model, data

    def close(self):
        pass


model, data = sm.load_quadrotor()
view = RecordingDashboard(max_syncs=600)               # 600 frames = 10 s of flight
mission = dashboard.run(view, model, data, speed=20.0)  # 20x real time: about half a second
last = view.frames[-1]
print(f"{len(view.frames)} frames, last at t = {last.t:.2f} s")
print(f"{last.image_id} camera images of shape {last.image.shape}, trail of {len(last.trail)} points")
print(f"battery {last.battery:.1f} %, waypoint {last.index}, lap {last.lap}")
assert all(a.t < b.t for a, b in zip(view.frames, view.frames[1:])), "time must increase"
print("OK")
