"""Cameras on the drone: FPV colour, FPV depth (for obstacles) and the downward camera."""
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import plotstyle
import quadlib as ql

# a few pillars and a gate in front of the drone (MjSpec, chapter 7)
spec = mujoco.MjSpec.from_file(str(ql.HERE / "quadrotor.xml"))
world = spec.worldbody
colors = [[0.85, 0.3, 0.25, 1], [0.25, 0.5, 0.85, 1], [0.95, 0.75, 0.2, 1]]
for i, (x, y) in enumerate([(2.5, 0.8), (4.0, -1.2), (6.0, 0.3)]):
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[x, y, 1.5], size=[0.2, 1.5, 0],
                   rgba=colors[i])
for y in (-0.6, 0.6):                                  # gate: two posts and a top bar
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[8, y, 1], size=[0.05, 0.05, 1],
                   rgba=[0.2, 0.8, 0.3, 1])
world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[8, 0, 2], size=[0.05, 0.65, 0.05],
               rgba=[0.2, 0.8, 0.3, 1])
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
mujoco.mj_forward(model, data)

no_props = mujoco.MjvOption()
no_props.geomgroup[1] = False                   # our propellers are in geom group 1

with mujoco.Renderer(model, height=240, width=320) as renderer:
    renderer.update_scene(data, camera="fpv")
    fpv_rgb = renderer.render()
    renderer.enable_depth_rendering()           # now render() returns metres, not colours
    renderer.update_scene(data, camera="fpv", scene_option=no_props)
    fpv_depth = renderer.render()
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera="down")
    down_rgb = renderer.render()

print("depth image:", fpv_depth.shape, fpv_depth.dtype)
# The camera is tilted 15 deg down, so rows above the horizon (row ~88 of 240)
# see only obstacles or sky, never the floor. Look for the nearest thing there.
upper = fpv_depth[:85]
row, col = np.unravel_index(np.argmin(upper), upper.shape)
side = "left" if col < 160 else "right"
print(f"nearest obstacle above the horizon: depth {upper.min():.2f} m "
      f"at pixel (row {row}, column {col}), {side} of centre")
print(f"farthest value (sky): {fpv_depth.max():.1f} m")

plotstyle.use()
fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
for ax, img, title in [(axes[0], fpv_rgb, "FPV camera"), (axes[2], down_rgb, "downward camera")]:
    ax.imshow(img)
    ax.set_title(title)
im = axes[1].imshow(np.clip(fpv_depth, 0, 12), cmap="Blues_r")
axes[1].set_title("FPV depth [m]")
fig.colorbar(im, ax=axes[1], fraction=0.035)
for ax in axes:
    ax.axis("off")
fig.savefig(plotstyle.IMG / "drone_cameras.png")
