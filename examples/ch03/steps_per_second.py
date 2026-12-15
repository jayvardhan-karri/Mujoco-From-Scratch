import time
from pathlib import Path

import mujoco

HERE = Path(__file__).parent
MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"

MODELS = {
    "pendulum": HERE / "pendulum.xml",
    "falling box": HERE / "falling_box.xml",
    "Unitree Go2 (scene)": MENAGERIE / "unitree_go2" / "scene.xml",
}

N_STEPS = 20_000

for label, path in MODELS.items():
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)   # Go2: start standing (lesson 3.7)

    start = time.perf_counter()          # wall-clock timer, in seconds
    for _ in range(N_STEPS):
        mujoco.mj_step(model, data)
    wall = time.perf_counter() - start

    sim = data.time                      # simulated seconds
    print(f"{label:20s} nv={model.nv:2d}  {N_STEPS / wall:9,.0f} steps/s  "
          f"simulated {sim:5.1f} s in {wall:5.2f} s wall  -> {sim / wall:6.0f}x real time")
