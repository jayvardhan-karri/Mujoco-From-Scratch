"""Chapter 12 quiz: print a gait diagram (which feet touch the ground) for the open-loop trot."""
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "unitree_go2" / "scene.xml"))
data = mujoco.MjData(model)
KP, KD = 80.0, 4.0
q_stand = model.key("home").qpos[7:].copy()
LEG_PHASE = [0.0, np.pi, np.pi, 0.0]                  # FL, FR, RL, RR
FEET = ["FL", "FR", "RL", "RR"]
foot_ids = [model.geom(name).id for name in FEET]


def trot_targets(t, freq=2.0, thigh_amp=0.3, knee_lift=0.5):
    q = q_stand.copy()
    for leg in range(4):
        phase = 2 * np.pi * freq * t + LEG_PHASE[leg]
        q[3 * leg + 1] += -thigh_amp * np.sin(phase)
        q[3 * leg + 2] += -knee_lift * max(0.0, np.cos(phase))
    return q


rows = {name: "" for name in FEET}
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
step = 0
while data.time < 3.0:
    q_target = q_stand if data.time < 1.0 else trot_targets(data.time - 1.0)
    data.ctrl[:] = KP * (q_target - data.qpos[7:]) - KD * data.qvel[6:]
    mujoco.mj_step(model, data)
    step += 1
    if data.time > 2.0 and step % 10 == 0:          # sample the last second at 50 Hz
        touching = {data.contact[i].geom1 for i in range(data.ncon)} | \
                   {data.contact[i].geom2 for i in range(data.ncon)}
        for name, gid in zip(FEET, foot_ids):
            rows[name] += "#" if gid in touching else "."

for name in FEET:
    print(name, rows[name])
