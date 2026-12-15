"""Lesson 17.9 exercise: a fourth backend that prints the status panel once per simulated second.

Useful on a server, in a test or over a slow SSH link. dashboard.run() is unchanged.
"""
import dashboard
import studio_mission as sm
import studio_overlay as so


class PrintDashboard:
    def __init__(self, seconds):
        self.seconds, self.next_print, self.frame = seconds, 0.0, None

    def alive(self):
        return self.frame is None or self.frame.t < self.seconds

    def show(self, frame):
        self.frame = frame
        if frame.t >= self.next_print:
            print("  ".join(f"{label} {value}" for label, value in so.status_rows(frame)[:4]))
            self.next_print += 1.0

    def sync(self, model, data):
        return model, data

    def close(self):
        print("closed")


model, data = sm.load_quadrotor()
view = PrintDashboard(seconds=4.0)
dashboard.run(view, model, data, speed=50.0)       # 50x real time
view.close()
