"""Turn a depth image into 3D points in the world frame (pinhole camera model)."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "demo_scene.xml"))
data = mujoco.MjData(model)
model.vis.quality.offsamples = 0
mujoco.mj_forward(model, data)

H, W, CAM = 240, 320, "overview"
with mujoco.Renderer(model, H, W) as renderer:
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=CAM)
    depth = renderer.render()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=CAM)
    seg = renderer.render()

# Focal length in pixels from the vertical field of view.
fovy = np.radians(model.cam_fovy[model.camera(CAM).id])
f = 0.5 * H / np.tan(fovy / 2)
cx, cy = (W - 1) / 2, (H - 1) / 2

# Pixel grid -> camera-frame points. MuJoCo cameras look along -Z, +Y is up.
rows, cols = np.indices((H, W))
x_cam = (cols - cx) * depth / f
y_cam = -(rows - cy) * depth / f
z_cam = -depth
points_cam = np.stack([x_cam, y_cam, z_cam], axis=-1).reshape(-1, 3)

# Camera frame -> world frame: p_world = cam_pos + R @ p_cam
R = data.cam(CAM).xmat.reshape(3, 3)
points_world = data.cam(CAM).xpos + points_cam @ R.T
print("point cloud:", points_world.shape)

# Check: the visible surface of the ball should sit about one radius from its centre.
ball = seg[:, :, 0].reshape(-1) == model.geom("ball").id
dist = np.linalg.norm(points_world[ball] - data.body("ball").xpos, axis=1)
print(f"{ball.sum()} ball points, distance to ball centre: "
      f"mean {dist.mean():.3f} m, min {dist.min():.3f} m, max {dist.max():.3f} m (radius 0.1)")
