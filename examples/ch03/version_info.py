import sys

import mujoco
import numpy as np

print(f"{'Python':20s} {sys.version.split()[0]}")
print(f"{'mujoco.__version__':20s} {mujoco.__version__}")          # the Python package
print(f"{'mj_versionString()':20s} {mujoco.mj_versionString()}")   # the C library inside it
print(f"{'mj_version()':20s} {mujoco.mj_version()}")               # same, as an integer
print(f"{'numpy':20s} {np.__version__}")
