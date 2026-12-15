"""Load an MJCF file and print a short summary of what MuJoCo built.

Usage (from the project root):
    .venv\\Scripts\\python.exe examples\\ch02\\check_model.py examples\\ch02\\primer.xml
"""
import sys

import mujoco

path = sys.argv[1]                      # the file name typed after the script name
model = mujoco.MjModel.from_xml_path(path)

print(f"loaded {path}")
print(f"bodies: {model.nbody}   geoms: {model.ngeom}   joints: {model.njnt}")
print(f"nq: {model.nq}   nv: {model.nv}   timestep: {model.opt.timestep} s")
