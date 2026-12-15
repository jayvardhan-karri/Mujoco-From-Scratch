"""Put the home-made rover (lesson 8.4) into the arena and drive it over the ramp."""
from pathlib import Path

import mujoco
from PIL import Image
from make_arena import make_arena
from snapshot import IMG_DIR

ROVER_XML = Path(__file__).parent / "include_demo" / "rover" / "rover.xml"

rover = mujoco.MjSpec.from_file(str(ROVER_XML))
rover.body("rover").add_camera(name="chase", pos=[-0.9, 0, 0.45], xyaxes=[0, -1, 0, 0.4, 0, 1],
                               mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM)
arena = make_arena(rover, prefix="rover/", pos=(-2.2, 1.6, 0), yaw=0, n_random_boxes=6, seed=3)

model = arena.compile()
data = mujoco.MjData(model)
print(f"{model.nbody} bodies, {model.ngeom} geoms, {model.nu} actuators, cameras:",
      [model.camera(i).name for i in range(model.ncam)])


def save_view(camera, filename):
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera=camera)
        Image.fromarray(renderer.render()).save(IMG_DIR / "ch08" / filename)


data.ctrl[:] = [12, 12]                                  # both wheels: drive straight ahead
for t in [1, 2, 3, 4, 5, 6, 7]:
    while data.time < t:
        mujoco.mj_step(model, data)
    x, y, z = data.body("rover/rover").xpos
    print(f"t={t} s  x={x:+.2f}  y={y:+.2f}  z={z:.3f}")
    if t == 3:
        save_view("overview", "arena_overview.png")
        save_view("rover/chase", "arena_chase.png")
save_view("top", "arena_top.png")
