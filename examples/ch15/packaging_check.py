"""MuJoCo 4 is split into several pip packages. Which ones do I have?"""
from importlib import metadata

for dist in ["mujoco", "mujoco-core", "mujoco-studio", "mujoco-studio-wasm", "glfw", "PyOpenGL"]:
    try:
        print(f"{dist:20s} {metadata.version(dist)}")
    except metadata.PackageNotFoundError:
        print(f"{dist:20s} (not installed)")

# What does the 'mujoco' metapackage pull in? (ignore optional 'extra' groups)
print("mujoco requires:", [r for r in metadata.requires("mujoco") if "extra" not in r])

# Which features are usable right now?
import mujoco
try:
    import mujoco.viewer  # needs glfw
    print("mujoco.viewer     : available")
except ImportError as e:
    print("mujoco.viewer     : missing ->", e)
try:
    import mujoco.studio  # comes from the mujoco-studio package
    print("mujoco.studio     : available")
except ImportError as e:
    print("mujoco.studio     : missing ->", e)
