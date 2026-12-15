"""Open the viewer on a model and data that we prepared ourselves."""
from pathlib import Path

import mujoco
import mujoco.viewer

XML_PATH = Path(__file__).parent / "demo_scene.xml"

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

# Start from the keyframe "ball_at_bottom" instead of the default pose.
key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "ball_at_bottom")
mujoco.mj_resetDataKeyframe(model, data, key_id)

print("Opening viewer. Close the window to continue.")
mujoco.viewer.launch(model, data)  # blocks until the window is closed

# The viewer stepped *our* data object, so we can inspect it afterwards.
print(f"Window closed at simulation time t = {data.time:.2f} s")
print("Ball position:", data.body("ball").xpos.round(3))
