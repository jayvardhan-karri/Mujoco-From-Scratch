# Open the interactive viewer on falling_box.xml from a script.
from pathlib import Path

import mujoco
import mujoco.viewer   # the viewer is a submodule: it must be imported explicitly

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "falling_box.xml"))
data = mujoco.MjData(model)

# Opens a window and runs the simulation until you close it. The call blocks:
# the line after it only runs once the window is closed.
mujoco.viewer.launch(model, data)
print("Viewer closed. Simulated time reached:", round(data.time, 3), "s")
