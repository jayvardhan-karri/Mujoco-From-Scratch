"""The drone's FPV camera at four fog levels (classic renderer). Writes site/img/ch17/fog_levels.png."""
from pathlib import Path

import mediapy
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "site" / "img" / "ch17" / "fog_levels.png"


def set_fog(model, start_m, end_m):
    """Fog from start_m to end_m metres in front of the camera (XML uses multiples of extent)."""
    model.vis.map.fogstart = start_m / model.stat.extent
    model.vis.map.fogend = end_m / model.stat.extent


model = mujoco.MjModel.from_xml_path(str(HERE / "fog_corridor.xml"))
data = mujoco.MjData(model)
data.qpos[:3] = [0, 0, 1.5]                     # hover 1.5 m up, nose along +x
mujoco.mj_forward(model, data)
print(f"extent {model.stat.extent:.0f} m; XML fog: {model.vis.map.fogstart * model.stat.extent:.0f}"
      f"-{model.vis.map.fogend * model.stat.extent:.0f} m")

levels = [("clear", None), ("light haze: 10-60 m", (10, 60)),
          ("fog: 3-25 m", (3, 25)), ("thick fog: 1-8 m", (1, 8))]
tiles = []
for name, fog in levels:
    if fog:
        set_fog(model, *fog)
    # The fog distances and colour are copied into the renderer's OpenGL context when it
    # is created, so every fog setting needs a NEW Renderer (see "common mistakes").
    with mujoco.Renderer(model, height=270, width=480) as renderer:
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = fog is not None   # off by default
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False      # see the warning
        renderer.update_scene(data, camera="fpv")
        img = renderer.render()
    tiles.append(img)
    print(f"{name:22s} mean brightness {img.mean():6.1f}, contrast (std) {img.std():5.1f}")

grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
mediapy.write_image(OUT, grid)
print("wrote", OUT.name, grid.shape)
