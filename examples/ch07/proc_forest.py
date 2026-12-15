"""Build a seeded random forest, check the spacing, and render two views."""
import mujoco
import numpy as np
from forest import make_forest
from snapshot import snapshot, IMG_DIR

spec = mujoco.MjSpec()
spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                 builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                 rgb1=[0.6, 0.8, 1.0], rgb2=[0.2, 0.3, 0.5], width=256, height=256)
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], rgba=[0.35, 0.5, 0.3, 1])
spec.worldbody.add_light(pos=[0, 0, 10], dir=[0, 0.3, -1],
                         type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
spec.worldbody.add_geom(name="takeoff_pad", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                        pos=[0, 0, 0.01], size=[0.5, 0.01, 0], rgba=[0.9, 0.2, 0.2, 1])

xy = make_forest(spec, n_trees=60, half_size=5.0, min_dist=0.9, clear_radius=1.5, seed=0)

# Check the minimum distance between any two trees
diff = xy[:, None, :] - xy[None, :, :]           # all pairwise differences (NumPy broadcasting)
dist = np.linalg.norm(diff, axis=-1) + np.eye(len(xy)) * 1e9   # ignore distance to itself
print(f"closest pair of trees: {dist.min():.2f} m apart")

model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print("ngeom:", model.ngeom)
snapshot(model, data, IMG_DIR / "ch07" / "forest_top.png", lookat=[0, 0, 0], distance=14.5,
         azimuth=90, elevation=-90, width=480, height=480, orthographic=True)
snapshot(model, data, IMG_DIR / "ch07" / "forest_persp.png", lookat=[0, 0, 1.0], distance=16,
         azimuth=210, elevation=-25)
