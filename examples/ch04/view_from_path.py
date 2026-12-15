"""Open the chapter 4 demo scene in MuJoCo's interactive viewer."""
from pathlib import Path

import mujoco.viewer

XML_PATH = Path(__file__).parent / "demo_scene.xml"

# Blocks until you close the window. The viewer runs the physics itself.
mujoco.viewer.launch_from_path(str(XML_PATH))
