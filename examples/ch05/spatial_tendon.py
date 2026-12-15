"""A spatial tendon routed through sites and around a pulley geom."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "biceps.xml"))
data = mujoco.MjData(model)



def tendon_lengths(angle):
    data.qpos[0] = angle
    mujoco.mj_forward(model, data)               # recompute kinematics + tendon paths
    return data.ten_length.copy()                # [biceps, triceps]


print("elbow  biceps: length  moment arm  wrapped?   triceps: length  wrapped?")
for deg in [0, 30, 60, 90, 120]:
    q, h = np.radians(deg), 1e-6
    moment_arm = -(tendon_lengths(q + h)[0] - tendon_lengths(q - h)[0]) / (2 * h)   # -dL/dq
    biceps, triceps = tendon_lengths(q)
    wrapped = data.ten_wrapnum > 2               # path points: 2 sites, +2 tangent points if wrapped
    print(f"{deg:3d}deg  {biceps:.4f} m   {moment_arm * 100:5.2f} cm  {str(wrapped[0]):5s}"
          f"      {triceps:.4f} m   {wrapped[1]}")

mujoco.mj_resetData(model, data)
for pull in [-5.0, -10.0, -15.0]:
    data.ctrl[0] = pull
    for _ in range(2500):                        # 5 s to settle
        mujoco.mj_step(model, data)
    print(f"tendon force {pull:6.1f} N -> elbow settles at {np.degrees(data.qpos[0]):5.1f} deg")
