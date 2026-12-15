"""Render a depth image (metres) and show it next to the colour image."""
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch04" / "depth.png"

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

with mujoco.Renderer(model, 240, 320) as renderer:
    renderer.update_scene(data, camera="overview")
    rgb = renderer.render()

    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera="overview")
    depth = renderer.render()
    renderer.disable_depth_rendering()

extent = model.stat.extent
print("depth:", depth.shape, depth.dtype)
print(f"clipping planes: near = {model.vis.map.znear:g} x {extent:.2f} = {model.vis.map.znear * extent:.3f} m, "
      f"far = {model.vis.map.zfar:g} x {extent:.2f} = {model.vis.map.zfar * extent:.1f} m")
print(f"nearest pixel: {depth.min():.2f} m, farthest pixel: {depth.max():.1f} m")
print(f"depth at image centre: {depth[120, 160]:.2f} m")

fig, axes = plt.subplots(1, 2, figsize=(8, 3))
axes[0].imshow(rgb)
axes[0].set_title("RGB")
shown = np.clip(depth, 0, 8)                 # sky is very far: clip it for display
im = axes[1].imshow(shown, cmap="viridis")
axes[1].set_title("depth (m), clipped at 8 m")
fig.colorbar(im, ax=axes[1], fraction=0.035)
for ax in axes:
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT, dpi=110)
