"""Render the quadrotor from a free camera, the chase camera and the FPV camera."""
from pathlib import Path

import mujoco
from PIL import Image

HERE = Path(__file__).resolve().parent
IMG = HERE.parents[1] / "site" / "img" / "ch11"

model = mujoco.MjModel.from_xml_path(str(HERE / "quadrotor.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
mujoco.mj_forward(model, data)

# hide the yellow rangefinder ray for these pictures
opt = mujoco.MjvOption()
opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False

free = mujoco.MjvCamera()                 # a free camera close to the drone
free.lookat[:] = data.body("quad").xpos
free.distance, free.azimuth, free.elevation = 0.8, -135, -28

with mujoco.Renderer(model, height=400, width=600) as renderer:
    for name, camera in [("quad_closeup", free), ("quad_chase", "chase"), ("quad_fpv", "fpv")]:
        renderer.update_scene(data, camera=camera, scene_option=opt)
        Image.fromarray(renderer.render()).save(IMG / f"{name}.png")
        print("saved", name)
