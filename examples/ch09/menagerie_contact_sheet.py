"""Render a grid of Menagerie robots into one image (site/img/ch09/contact_sheet.png)."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT / "third_party" / "mujoco_menagerie"
OUT = ROOT / "site" / "img" / "ch09" / "contact_sheet.png"

# (label, scene file, camera azimuth, zoom factor)
ROBOTS = [
    ("franka_emika_panda", "scene.xml", 135, 1.0),
    ("franka_fr3", "scene.xml", 135, 1.0),
    ("universal_robots_ur5e", "scene.xml", 135, 1.0),
    ("kinova_gen3", "scene.xml", 135, 1.0),
    ("kuka_iiwa_14", "scene.xml", 135, 1.0),
    ("robotiq_2f85", "scene.xml", 135, 0.6),
    ("shadow_hand", "scene_right.xml", 160, 0.6),
    ("aloha", "scene.xml", 90, 0.75),
    ("unitree_go2", "scene.xml", 135, 1.2),
    ("unitree_g1", "scene.xml", 150, 1.25),
    ("boston_dynamics_spot", "scene.xml", 135, 1.0),
    ("skydio_x2", "scene.xml", 135, 3.0),
]
TILE_W, TILE_H, COLS = 240, 200, 4


def render_robot(folder, scene, azimuth, zoom):
    model = mujoco.MjModel.from_xml_path(str(MENAGERIE / folder / scene))
    data = mujoco.MjData(model)
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)  # use the robot's first keyframe
    mujoco.mj_forward(model, data)

    cam = mujoco.MjvCamera()
    # Aim the camera at the box that contains all body origins.
    pts = data.xpos[1:]                       # world positions of all bodies (skip world)
    center = (pts.min(axis=0) + pts.max(axis=0)) / 2
    radius = np.linalg.norm(pts - center, axis=1).max() + 0.15
    cam.lookat[:] = center
    cam.distance = 2.6 * radius * zoom
    cam.azimuth, cam.elevation = azimuth, -20
    with mujoco.Renderer(model, height=TILE_H, width=TILE_W) as renderer:
        renderer.update_scene(data, camera=cam)
        return renderer.render()


sheet = Image.new("RGB", (COLS * TILE_W, 3 * TILE_H), "white")
draw = ImageDraw.Draw(sheet)
for k, (folder, scene, az, zoom) in enumerate(ROBOTS):
    x, y = (k % COLS) * TILE_W, (k // COLS) * TILE_H
    sheet.paste(Image.fromarray(render_robot(folder, scene, az, zoom)), (x, y))
    draw.rectangle([x, y, x + TILE_W, y + 16], fill=(0, 0, 0))
    draw.text((x + 4, y + 2), folder, fill=(255, 255, 255))
    print(f"rendered {folder}/{scene}")

sheet = sheet.quantize(colors=256)  # palette PNG: much smaller file
sheet.save(OUT, optimize=True)
print("saved", OUT.relative_to(ROOT), f"({OUT.stat().st_size // 1024} KB)")
