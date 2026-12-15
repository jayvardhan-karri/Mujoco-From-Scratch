"""Exercise solution: remove the velocity lag of a position servo by 'leading' the target.

A position actuator makes force = kp * (ctrl - q) - kv * qdot. While the joint follows a
trajectory at speed qdot_des, the kv term only vanishes if ctrl is ahead of q_des by
(kv / kp) * qdot_des. So we command ctrl = q_des + (kv / kp) * qdot_des.
"""
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "franka_emika_panda" / "scene.xml"))
HOME = model.key("home").qpos[:7].copy()
GOAL = np.array([0.8, 0.4, 0.0, -1.8, 0.0, 2.2, 0.0])
T = 2.0
kp = -model.actuator_biasprm[:7, 1]               # 4500, 4500, 3500, ...
kv = -model.actuator_biasprm[:7, 2]               # 450, 450, 350, ...

for lead in [False, True]:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    worst = np.zeros(7)
    while data.time < T:
        s = data.time / T
        q_des = HOME + (GOAL - HOME) * (10 * s**3 - 15 * s**4 + 6 * s**5)
        qd_des = (GOAL - HOME) * (30 * s**2 - 60 * s**3 + 30 * s**4) / T
        data.ctrl[:7] = q_des + (kv / kp) * qd_des if lead else q_des
        mujoco.mj_step(model, data)
        worst = np.maximum(worst, np.abs(data.qpos[:7] - q_des))
    print(f"lead={lead!s:5}: max tracking error per joint (mrad) = {(worst * 1000).round(1)}")
