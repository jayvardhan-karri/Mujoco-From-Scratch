"""Load a scene with three mesh files, inspect the meshes, and simulate it."""
from pathlib import Path

import mujoco
from snapshot import snapshot, IMG_DIR

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "mesh_scene.xml"))
data = mujoco.MjData(model)

for i in range(model.nmesh):
    print(f"mesh {model.mesh(i).name:10s} {model.mesh_vertnum[i]:4d} vertices "
          f"{model.mesh_facenum[i]:4d} faces")
for body in ["ramp", "rotor", "cup", "ball"]:
    print(f"body {body:6s} mass {model.body(body).mass[0]:.4f} kg")

data.ctrl[model.actuator("spin").id] = 50.0        # spin the propeller at 50 rad/s
while data.time < 1.5:
    mujoco.mj_step(model, data)
print(f"propeller speed: {data.joint('spin').qvel[0]:.1f} rad/s")
print(f"ball height: {data.body('ball').xpos[2]:.3f} m  (cup rim at 0.12 m, cup floor at 0.01 m)")
snapshot(model, data, IMG_DIR / "ch08" / "mesh_scene.png", lookat=[0, 0, 0.1], distance=1.4,
         azimuth=140, elevation=-25)
