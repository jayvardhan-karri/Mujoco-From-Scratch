"""Where do mass and inertia come from? (lesson 2.7)"""
from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=4, suppress=True)

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "mass_inertia.xml"))

print(f"{'body':14s} {'mass (kg)':>10s}   diagonal inertia (kg m^2)")
for i in range(1, model.nbody):
    print(f"{model.body(i).name:14s} {model.body_mass[i]:10.4f}   {model.body_inertia[i]}")
