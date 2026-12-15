"""Fly the demo-scene "drone" in a circle and render its FPV and chase views."""
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "site" / "img" / "ch04" / "drone_fpv_chase.png"

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)

CENTER, RADIUS, HEIGHT = (-1.0, 0.0), 1.8, 1.0   # circle centre (m), radius (m), altitude (m)
OMEGA, PHASE = 0.5, -1.8                           # angular speed (rad/s), start angle (rad)


def place_drone(t):
    """Move the mocap drone along a circle, nose pointing along its velocity."""
    angle = PHASE + OMEGA * t
    yaw = angle + math.pi / 2                 # direction of travel (counter-clockwise)
    data.mocap_pos[0] = [CENTER[0] + RADIUS * math.cos(angle),
                         CENTER[1] + RADIUS * math.sin(angle), HEIGHT]
    data.mocap_quat[0] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]   # [w, x, y, z]
    return math.degrees(yaw)


chase = mujoco.MjvCamera()
chase.type = mujoco.mjtCamera.mjCAMERA_TRACKING
chase.trackbodyid = model.body("drone").id
chase.distance, chase.elevation = 1.2, -15

while data.time < 2.5:
    yaw_deg = place_drone(data.time)
    mujoco.mj_step(model, data)

with mujoco.Renderer(model, 240, 320) as renderer:
    views = []
    renderer.update_scene(data, camera="fpv")      # camera fixed to the drone body
    views.append(renderer.render())
    chase.azimuth = yaw_deg                        # look the way the drone flies
    renderer.update_scene(data, camera=chase)
    views.append(renderer.render())
    renderer.update_scene(data, camera="overview")
    views.append(renderer.render())

print(f"t = {data.time:.2f} s, drone at {data.body('drone').xpos.round(2)}, yaw = {yaw_deg:.0f} deg")
Image.fromarray(np.hstack(views)).save(OUT)
