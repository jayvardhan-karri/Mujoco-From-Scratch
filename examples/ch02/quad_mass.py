"""Mass, centre of mass and inertia of the drone body "quad" (lesson 2.7).

Usage: quad_mass.py [model.xml]     (default: quad_frame_body.xml)
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=5, suppress=True)

default_path = Path(__file__).parent / "quad_frame_body.xml"
path = sys.argv[1] if len(sys.argv) > 1 else str(default_path)
model = mujoco.MjModel.from_xml_path(path)
quad = model.body("quad")

print(f"mass           = {quad.mass[0]:.3f} kg")
print(f"centre of mass = {quad.ipos} m (in the body frame)")

# MuJoCo stores inertia along the body's principal axes (rotated by iquat).
# Rotate it back into the drone's own x (forward), y (left), z (up) axes:
R = np.zeros(9)
mujoco.mju_quat2Mat(R, quad.iquat)
R = R.reshape(3, 3)
inertia_body = R @ np.diag(quad.inertia) @ R.T
print("inertia about x, y, z =", np.diag(inertia_body), "kg m^2")
