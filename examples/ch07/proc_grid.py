"""A 9 x 9 grid of pillars whose heights follow a smooth wave."""
import mujoco
import numpy as np
from snapshot import snapshot, IMG_DIR

spec = mujoco.MjSpec()
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.85, 0.85, 0.8, 1])
spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], castshadow=False)
spec.worldbody.add_light(pos=[3, -3, 3], dir=[-1, 1, -1])

n, spacing = 9, 0.5
for i in range(n):
    for j in range(n):
        x = (i - (n - 1) / 2) * spacing           # centre the grid on the origin
        y = (j - (n - 1) / 2) * spacing
        t = 0.5 + 0.5 * np.sin(x * 1.5) * np.cos(y * 1.5)   # a number between 0 and 1
        height = 0.3 + 0.5 * t                          # 0.3 m ... 0.8 m
        spec.worldbody.add_geom(
            name=f"pillar_{i}_{j}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y, height / 2],                # a box is centred on pos
            size=[0.1, 0.1, height / 2],           # half-sizes!
            rgba=[t, 0.4, 1 - t, 1],                # blue (low) to red (high)
        )

model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print("geoms:", model.ngeom, " tallest pillar:", round(2 * model.geom_size[1:, 2].max(), 3), "m")
snapshot(model, data, IMG_DIR / "ch07" / "proc_grid.png",
         lookat=[0, 0, 0.2], distance=6.5, azimuth=120, elevation=-40)
