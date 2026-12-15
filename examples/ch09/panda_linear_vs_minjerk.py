"""Same move, two interpolations: straight-line (linear) vs minimum-jerk. Compare peak torques."""
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "franka_emika_panda" / "scene.xml"))
HOME = model.key("home").qpos[:7].copy()
GOAL = np.array([0.8, 0.4, 0.0, -1.8, 0.0, 2.2, 0.0])
T = 1.0                                          # one-second move


def linear(s):
    return s                                     # constant speed, sudden start/stop


def min_jerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5      # smooth start/stop


for name, blend in [("linear", linear), ("min-jerk", min_jerk)]:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    peak_force = np.zeros(7)
    while data.time < T + 0.5:                   # move, then 0.5 s to settle
        s = min(data.time / T, 1.0)
        data.ctrl[:7] = HOME + (GOAL - HOME) * blend(s)
        mujoco.mj_step(model, data)
        peak_force = np.maximum(peak_force, np.abs(data.actuator_force[:7]))
    print(f"{name:9s} peak |torque| (N m): {peak_force.round(1)}")
    print(f"{'':9s} final error (rad):  {(data.qpos[:7] - GOAL).round(4)}")
