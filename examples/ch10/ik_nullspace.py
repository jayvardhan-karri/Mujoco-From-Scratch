"""Redundancy: the Panda has 7 joints for a 6-number pose task. Use the spare DoF wisely.

Trace a circle with the gripper 3 times, chaining IK solutions (each solve starts where
the last one ended), with and without a "posture" task in the nullspace.
"""
import mujoco
import numpy as np

from ik import solve_ik
from panda_utils import load_panda

model, data = load_panda()
down = np.array([0.0, 1.0, 0.0, 0.0])                 # gripper pointing down
start = np.array([0.65, 0.0, 0.3])
q_ref, _ = solve_ik(model, data, "ee", start, down)   # a comfortable pose at the start point

for posture in [None, q_ref]:
    data.qpos[:7] = q_ref
    lap_end = []
    for lap in range(3):
        for k in range(1, 37):                        # 36 targets, 10 degrees apart
            a = np.radians(10 * k)
            target = np.array([0.5 + 0.15 * np.cos(a), 0.15 * np.sin(a), 0.3])
            q, err = solve_ik(model, data, "ee", target, down, q_posture=posture)
            data.qpos[:7] = q
        lap_end.append(q)                             # back at `start` after every lap
    label = "no posture task " if posture is None else "posture = q_ref "
    drift = [np.linalg.norm(qe - q_ref) for qe in lap_end]
    print(f"{label} |q - q_ref| after laps 1,2,3: "
          + ", ".join(f"{d:.3f}" for d in drift) + " rad")
