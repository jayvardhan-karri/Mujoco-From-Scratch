"""How a mesh's mass is computed: the four <mesh inertia="..."> modes on a concave cup."""
from pathlib import Path

import mujoco

ASSETS = Path(__file__).parent / "assets"

for mode in ["legacy", "convex", "exact", "shell"]:
    xml = f"""
    <mujoco>
      <compiler meshdir="{ASSETS.as_posix()}"/>
      <asset><mesh name="cup" file="cup.stl" inertia="{mode}"/></asset>
      <worldbody>
        <body name="cup"><freejoint/><geom type="mesh" mesh="cup"/></body>
      </worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    print(f"{mode:7s} mass = {model.body('cup').mass[0]:8.4f} kg   "
          f"centre of mass z = {model.body('cup').ipos[2]:.4f} m")
