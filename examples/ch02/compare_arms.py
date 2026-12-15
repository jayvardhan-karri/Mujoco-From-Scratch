"""Do the two arm files really compile to the same model? (lesson 2.11)"""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
FIELDS = ["body_pos", "body_mass", "body_inertia", "geom_type", "geom_size", "geom_pos",
          "geom_rgba", "jnt_type", "jnt_axis", "jnt_range", "dof_damping", "dof_armature"]

models = {}
for name in ["arm_no_defaults.xml", "arm_defaults.xml"]:
    text = (HERE / name).read_text()
    models[name] = mujoco.MjModel.from_xml_string(text)
    counts = ", ".join(f"{attr}= x{text.count(" " + attr + "=")}" for attr in ["damping", "armature", "rgba", "type"])
    print(f"{name:20s} {counts}")

a, b = models.values()
for field in FIELDS:
    same = np.allclose(getattr(a, field), getattr(b, field))
    print(f"  {field:13s} identical: {same}")
