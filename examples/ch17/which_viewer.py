"""Which viewers can this machine use? Checks without opening a window, then suggests one."""
import importlib.util
import os
import platform
import sys

import mujoco

system = platform.system()                       # 'Windows', 'Linux' or 'Darwin' (macOS)
display = system != "Linux" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
in_notebook = "ipykernel" in sys.modules
print(f"{system}, Python {platform.python_version()}, mujoco {mujoco.__version__}")
print(f"  screen available       : {display}")
print(f"  MUJOCO_GL              : {os.environ.get('MUJOCO_GL', '(unset)')}")
print(f"  running in a notebook  : {in_notebook}")

try:                                             # offscreen rendering = notebook style works
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>")
    with mujoco.Renderer(model, height=32, width=32) as renderer:
        renderer.update_scene(mujoco.MjData(model))
        renderer.render()
    offscreen = True
except Exception as error:                      # e.g. no OpenGL on a headless box
    offscreen = False
    print(f"  offscreen render failed: {error}")
print(f"  mujoco.Renderer        : {'works' if offscreen else 'NOT available'}")
studio = importlib.util.find_spec("mujoco.studio") is not None
print(f"  mujoco.studio          : {'installed' if studio else 'not installed (mujoco-core only?)'}")

print("suggestion:")
if in_notebook or not display:
    print("  no screen here -> notebook style (Renderer + mediapy), or Studio with gfx='web'"
          " and an ssh tunnel to watch from your laptop")
elif system == "Darwin":
    print("  macOS -> classic viewer, but run launch_passive scripts with mjpython")
else:
    print("  desktop -> classic mujoco.viewer for quick scripts, Studio for custom panels")
