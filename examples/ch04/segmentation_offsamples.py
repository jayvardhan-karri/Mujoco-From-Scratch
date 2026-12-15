"""Anti-aliasing blends ID colours at object edges. offsamples=0 fixes it."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "demo_scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
ball_id = model.geom("ball").id

for samples in [4, 0]:
    model.vis.quality.offsamples = samples      # must be set BEFORE creating the Renderer
    with mujoco.Renderer(model, 240, 320) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="overview")
        seg = renderer.render()
    rows, cols = np.nonzero(seg[:, :, 0] == ball_id)
    stray = np.sum(np.abs(cols - np.median(cols)) > 20)   # "ball" pixels far from the ball
    print(f"offsamples={samples}: {rows.size} ball pixels, {stray} of them in the wrong place")
