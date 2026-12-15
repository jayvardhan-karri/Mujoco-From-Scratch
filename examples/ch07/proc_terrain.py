"""Procedural heightfield terrain from a NumPy array, with balls rolling on it."""
import mujoco
import numpy as np
from snapshot import snapshot, IMG_DIR

nrow = ncol = 64
rng = np.random.default_rng(seed=3)
x = np.linspace(-1, 1, ncol)                  # columns go along x
y = np.linspace(-1, 1, nrow)                  # rows go along y (row 0 is at -y)
X, Y = np.meshgrid(x, y)                      # two (nrow, ncol) grids of coordinates
height = 0.3 * np.sin(3 * X) * np.cos(2 * Y)  # gentle waves
for _ in range(8):                            # plus 8 random bumps
    cx, cy = rng.uniform(-1, 1, size=2)
    height += rng.uniform(0.2, 0.6) * np.exp(-((X - cx)**2 + (Y - cy)**2) / 0.05)

spec = mujoco.MjSpec()
spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                 rgb1=[0.6, 0.8, 1.0], rgb2=[0.2, 0.3, 0.5], width=256, height=256)
spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                 rgb1=[0.45, 0.55, 0.35], rgb2=[0.4, 0.5, 0.3], width=256, height=256)
mat = spec.add_material(name="ground", texrepeat=[8, 8])
mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
spec.add_hfield(name="terrain", nrow=nrow, ncol=ncol,
                size=[4, 4, 1.0, 0.1],                # x half-size, y half-size, max height, base depth
                userdata=height.ravel().tolist())     # nrow*ncol numbers, row by row
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain", material="ground")
spec.worldbody.add_light(pos=[0, 0, 6], dir=[0, 0.5, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

for k in range(6):                                    # drop six balls from 2 m
    ball = spec.worldbody.add_body(name=f"ball{k}", pos=[-2.5 + k, 0.5 * (-1) ** k, 2])
    ball.add_freejoint()
    ball.add_geom(size=[0.15, 0, 0], rgba=[0.9, 0.3 + 0.1 * k, 0.1, 1])

model = spec.compile()
print("stored heights range:", model.hfield_data.min(), "to", model.hfield_data.max())
data = mujoco.MjData(model)
while data.time < 3.0:
    mujoco.mj_step(model, data)
print("ball heights after 3 s:", [round(float(data.body(f"ball{k}").xpos[2]), 2) for k in range(6)])
snapshot(model, data, IMG_DIR / "ch07" / "proc_terrain.png", lookat=[0, 0, 0.2], distance=9,
         azimuth=120, elevation=-30)
