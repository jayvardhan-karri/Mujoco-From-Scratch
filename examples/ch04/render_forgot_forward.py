"""The classic blank-image bug: rendering before any mj_forward/mj_step."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch04" / "forgot_forward.png"

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)

with mujoco.Renderer(model, 240, 320) as renderer:
    renderer.update_scene(data, camera="overview")     # BUG: poses not computed yet
    before = renderer.render()
    print("camera position before mj_forward:", data.cam("overview").xpos)

    mujoco.mj_forward(model, data)                     # FIX
    renderer.update_scene(data, camera="overview")
    after = renderer.render()
    print("camera position after  mj_forward:", data.cam("overview").xpos)

print(f"mean brightness: before {before.mean():.0f}, after {after.mean():.0f}")
Image.fromarray(np.hstack([before, after])).save(OUT)
