"""Exercise solution: fly the 11.5 waypoints with the Skydio X2 using min-jerk segments."""
from pathlib import Path

import mujoco
import numpy as np

import quadlib as ql
from waypoints import WAYPOINTS

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model, data = ql.load_quadrotor(MENAGERIE / "skydio_x2" / "scene.xml")   # hover keyframe, z = 0.3
ctrl = ql.FlightController(model, body="x2", dt=model.opt.timestep)

points = np.vstack([data.qpos[:3], WAYPOINTS])
durations = [max(1.5, np.linalg.norm(b - a) / 1.5) for a, b in zip(points[:-1], points[1:])]
starts = np.concatenate([[0], np.cumsum(durations)])

errors = []
while data.time < starts[-1] + 1.0:
    k = min(np.searchsorted(starts, data.time, side="right") - 1, len(durations) - 1)
    ref = ql.min_jerk(points[k], points[k + 1], durations[k], data.time - starts[k])
    s = ql.state_from_freejoint(data)
    data.ctrl[:] = ctrl.update(s, *ref)
    mujoco.mj_step(model, data)
    errors.append(np.linalg.norm(s["pos"] - ref[0]))
print(f"flight time {starts[-1]:.2f} s, final position {data.qpos[:3].round(3)}")
print(f"tracking error: max {max(errors)*100:.1f} cm, mean {np.mean(errors)*100:.1f} cm")
