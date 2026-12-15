"""How fast does MuJoCo step different models on this PC? (numbers depend on your CPU)"""
import time
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT / "third_party" / "mujoco_menagerie"

BOXES = """
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    {boxes}
  </worldbody>
</mujoco>
"""


def box_pile(n):
    """n boxes in a loose column-grid, falling onto the floor and onto each other."""
    bodies = [f'<body pos="{(i % 4) * 0.12} {(i // 4 % 4) * 0.12} {0.1 + (i // 16) * 0.12}">'
              f'<freejoint/><geom type="box" size="0.05 0.05 0.05"/></body>' for i in range(n)]
    return mujoco.MjModel.from_xml_string(BOXES.format(boxes="\n".join(bodies)))


def steps_per_second(model, keyframe=None, seconds=1.0):
    data = mujoco.MjData(model)
    if keyframe is not None:
        mujoco.mj_resetDataKeyframe(model, data, keyframe)
    for _ in range(500):                         # warm up (and let piles settle into contact)
        mujoco.mj_step(model, data)
    n, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        for _ in range(100):
            mujoco.mj_step(model, data)
        n += 100
    rate = n / (time.perf_counter() - start)
    return rate, data.ncon, rate * model.opt.timestep   # steps/s, contacts, x real time


models = {
    "pendulum (ch05)": (mujoco.MjModel.from_xml_path(str(ROOT / "examples/ch05/pendulum.xml")), None),
    "16 boxes": (box_pile(16), None),
    "64 boxes": (box_pile(64), None),
    "Unitree Go2 (meshes)": (mujoco.MjModel.from_xml_path(str(MENAGERIE / "unitree_go2/scene.xml")), 0),
    "Skydio X2": (mujoco.MjModel.from_xml_path(str(MENAGERIE / "skydio_x2/scene.xml")), 0),
}
print(f"{'model':22s} {'nv':>4s} {'ncon':>5s} {'steps/s':>10s} {'x real time':>12s}")
for name, (model, key) in models.items():
    rate, ncon, rt = steps_per_second(model, key)
    print(f"{name:22s} {model.nv:4d} {ncon:5d} {rate:10,.0f} {rt:12,.0f}")
