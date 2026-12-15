"""How fast does MuJoCo simulate when nothing slows it down?"""
import time
from pathlib import Path

import mujoco

XML_PATH = Path(__file__).parent / "demo_scene.xml"
model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

wall_start = time.perf_counter()
while data.time < 5.0:
    mujoco.mj_step(model, data)
wall = time.perf_counter() - wall_start

print(f"simulated time: {data.time:.3f} s")
print(f"wall-clock time: {wall:.3f} s")
print(f"speed: {data.time / wall:.0f}x faster than real time")
