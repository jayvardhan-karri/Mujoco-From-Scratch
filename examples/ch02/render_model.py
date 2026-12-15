"""Render an MJCF model to a PNG image (used for the figures of chapter 2).

Usage (from the project root):
    .venv\\Scripts\\python.exe examples\\ch02\\render_model.py examples\\ch02\\hello_ball.xml out.png

Optional flags:
    --azimuth 135 --elevation -20 --distance 2.5 --lookat 0 0 0.3   free camera placement
    --camera NAME        use a camera defined in the XML instead
    --steps N            simulate N steps before taking the picture
    --frames             draw the body frames (red = x, green = y, blue = z)
    --framescale S       make the frame arrows S times longer/thicker (e.g. 0.5)
    --labels             write each geom's name next to it
    --bodylabels         write each body's name next to it
    --sites              show all site groups
    --width W --height H image size (default 640 x 480)

You do not need to understand this file yet: chapter 4 explains cameras and
offscreen rendering properly (lessons 4.4-4.6).
"""
import argparse

import mujoco
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("xml")
parser.add_argument("png")
parser.add_argument("--azimuth", type=float, default=135.0)
parser.add_argument("--elevation", type=float, default=-20.0)
parser.add_argument("--distance", type=float, default=None)
parser.add_argument("--lookat", type=float, nargs=3, default=None)
parser.add_argument("--camera", default=None)
parser.add_argument("--steps", type=int, default=0)
parser.add_argument("--frames", action="store_true")
parser.add_argument("--framescale", type=float, default=1.0)
parser.add_argument("--labels", action="store_true")
parser.add_argument("--bodylabels", action="store_true")
parser.add_argument("--sites", action="store_true")
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--height", type=int, default=480)
args = parser.parse_args()

model = mujoco.MjModel.from_xml_path(args.xml)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)           # compute positions without moving time
for _ in range(args.steps):
    mujoco.mj_step(model, data)

options = mujoco.MjvOption()
if args.frames:
    options.frame = mujoco.mjtFrame.mjFRAME_BODY
    model.vis.scale.framelength *= args.framescale
    model.vis.scale.framewidth *= args.framescale
if args.labels:
    options.label = mujoco.mjtLabel.mjLABEL_GEOM
if args.bodylabels:
    options.label = mujoco.mjtLabel.mjLABEL_BODY
if args.sites:
    options.sitegroup[:] = 1

if args.camera is not None:
    camera = args.camera
else:
    camera = mujoco.MjvCamera()          # a free camera we place ourselves
    camera.azimuth = args.azimuth
    camera.elevation = args.elevation
    camera.distance = args.distance if args.distance else 2.0 * model.stat.extent
    camera.lookat[:] = args.lookat if args.lookat else model.stat.center

with mujoco.Renderer(model, height=args.height, width=args.width) as renderer:
    renderer.update_scene(data, camera=camera, scene_option=options)
    pixels = renderer.render()

Image.fromarray(pixels).save(args.png, optimize=True)
print(f"saved {args.png} ({args.width}x{args.height})")
