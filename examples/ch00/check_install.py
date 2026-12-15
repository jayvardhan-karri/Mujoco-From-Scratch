# Check that the course environment is complete: Python version, packages, and a tiny simulation.
import sys
from importlib.metadata import PackageNotFoundError, version

import mujoco

print(f"Python {sys.version.split()[0]} at {sys.executable}")
print(f"MuJoCo {mujoco.__version__} (C library reports {mujoco.mj_versionString()})")

PACKAGES = ["mujoco", "mujoco-core", "mujoco-studio", "numpy", "scipy", "matplotlib",
            "mediapy", "imageio", "imageio-ffmpeg", "gymnasium", "stable-baselines3"]
for name in PACKAGES:
    try:
        print(f"  {name:<18} {version(name)}")
    except PackageNotFoundError:
        print(f"  {name:<18} NOT INSTALLED")

# A one-sphere world, stepped for one simulated second.
model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size="0.1"/></body></worldbody></mujoco>')
data = mujoco.MjData(model)
while data.time < 1.0:
    mujoco.mj_step(model, data)
print(f"Smoke test: after {data.time:.3f} s the sphere is at z = {data.qpos[2]:.3f} m. All good!")
