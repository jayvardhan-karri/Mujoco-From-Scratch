"""Draw the ball's trajectory as custom markers on top of a rendered image."""
from pathlib import Path

import mediapy
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch04" / "trajectory_trace.png"

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)


def add_marker(scene, geom_type, size, pos, rgba, label=""):
    """Append one visual-only geom to an MjvScene and return it."""
    if scene.ngeom >= scene.maxgeom:
        raise RuntimeError("scene is full: create it with a larger max_geom")
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, geom_type, np.asarray(size, float), np.asarray(pos, float),
                        np.eye(3).flatten(), np.asarray(rgba, np.float32))
    geom.label = label
    scene.ngeom += 1
    return geom


# Simulate 2.5 s and remember where the ball was every 0.05 s.
trail = []
while data.time < 2.5:
    mujoco.mj_step(model, data)
    if len(trail) < data.time / 0.05:
        trail.append(data.body("ball").xpos.copy())
print(f"recorded {len(trail)} trail points")

with mujoco.Renderer(model, 360, 480) as renderer:
    renderer.update_scene(data, camera="side")        # 1) the normal scene...
    scene = renderer.scene
    for i, p in enumerate(trail):                      # 2) ...plus our markers
        add_marker(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.015, 0, 0], p, [1, 1, 0, 1])
        if i > 0:                                      # a line between neighbours
            line = add_marker(scene, mujoco.mjtGeom.mjGEOM_LINE, [0, 0, 0], [0, 0, 0], [1, 1, 0, 1])
            mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_LINE, 3, trail[i - 1], p)
    top = data.body("ball").xpos + [0, 0, 0.25]
    add_marker(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.03, 0, 0], top, [1, 0, 0, 0.5],
               label=f"t = {data.time:.1f} s")
    print(f"scene now holds {scene.ngeom} geoms (max {scene.maxgeom})")
    image = renderer.render()                          # 3) render everything

mediapy.write_image(OUT, image)
