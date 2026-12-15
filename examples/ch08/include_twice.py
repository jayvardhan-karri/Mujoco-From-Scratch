"""MuJoCo 4: including the same file twice is an error. Use attach for copies instead."""
from pathlib import Path

import mujoco

ROVER_DIR = Path(__file__).parent / "include_demo" / "rover"

try:
    mujoco.MjModel.from_xml_path(str(ROVER_DIR / "two_rovers.xml"))
except ValueError as err:
    print(err)

# Two rovers, the right way: one spec per copy, each with its own prefix
world = mujoco.MjSpec.from_file(str(ROVER_DIR / "scene.xml"))      # contains rover no. 1
for i, y in enumerate([0.5, -0.5]):
    copy = mujoco.MjSpec.from_file(str(ROVER_DIR / "rover.xml"))
    world.attach(copy, prefix=f"rover{i + 2}/", frame=world.worldbody.add_frame(pos=[0, y, 0]))
model = world.compile()
print("rovers:", [model.body(b).name for b in range(model.nbody) if model.body(b).name.endswith("rover")])
print("actuators:", model.nu)
