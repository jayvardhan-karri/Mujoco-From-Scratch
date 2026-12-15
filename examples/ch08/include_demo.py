"""Menagerie-style files: rover.xml (robot) + scene.xml (world) joined with <include>."""
from pathlib import Path

import mujoco
from snapshot import snapshot, IMG_DIR

DEMO = Path(__file__).parent / "include_demo"

# 1. The scene next to the robot file: works
model = mujoco.MjModel.from_xml_path(str(DEMO / "rover" / "scene.xml"))
print("scene.xml:", model.nbody, "bodies,", model.nu, "actuators,", model.nmat, "material(s)")
data = mujoco.MjData(model)
data.ctrl[:] = [10, 10]                       # both wheels forward
while data.time < 2.0:
    mujoco.mj_step(model, data)
print(f"rover drove to x = {data.body('rover').xpos[0]:.2f} m")
snapshot(model, data, IMG_DIR / "ch08" / "include_rover.png", lookat=data.body("rover").xpos,
         distance=0.9, azimuth=150, elevation=-25)

# 2. A scene in the PARENT folder including rover/rover.xml: the mesh path breaks
try:
    mujoco.MjModel.from_xml_path(str(DEMO / "arena_scene.xml"))
except ValueError as err:
    print("arena_scene.xml ->", str(err).splitlines()[0])

# 3. The robust alternative: load the robot file as its own spec and attach it (lesson 7.4)
arena = mujoco.MjSpec()
arena.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1])
rover = mujoco.MjSpec.from_file(str(DEMO / "rover" / "rover.xml"))  # paths relative to rover.xml
arena.attach(rover, prefix="r1/", frame=arena.worldbody.add_frame(pos=[0, 0.5, 0]))
model = arena.compile()
print("attached: meshes", [model.mesh(i).name for i in range(model.nmesh)], " actuators", model.nu)
