"""Chapter 12 quiz: find the largest 0.1 s sideways push the standing Go2 survives."""
from pathlib import Path

import mujoco

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "unitree_go2" / "scene.xml"))
data = mujoco.MjData(model)
KP, KD = 80.0, 4.0
q_target = model.key("home").qpos[7:].copy()
base = model.body("base").id


def survives(force):
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    while data.time < 4.0:
        data.ctrl[:] = KP * (q_target - data.qpos[7:]) - KD * data.qvel[6:]
        data.xfrc_applied[base, 1] = force if 1.0 <= data.time < 1.1 else 0.0
        mujoco.mj_step(model, data)
    w, x, y, z = data.qpos[3:7]
    return 1 - 2 * (x * x + y * y) > 0.9          # trunk z-axis within ~25 deg of vertical


for force in range(100, 260, 10):
    ok = survives(force)
    print(f"{force:4d} N -> {'stands' if ok else 'falls'}")
    if not ok:
        break
