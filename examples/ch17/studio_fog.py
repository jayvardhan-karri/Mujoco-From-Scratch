# check_site: skip   (opens a MuJoCo Studio window; run it yourself, it closes after --seconds)
"""Does MuJoCo Studio (Filament renderer) show fog? Open the fog corridor in Studio and look.

  --fog classic    the <visual><map fogstart fogend> of fog_corridor.xml only (what mujoco.viewer uses)
  --fog filament   additionally the Filament fog switches, as <custom><numeric name="filament.fog.*">
Run:  python studio_fog.py --fog filament [--seconds 15] [--gfx web]
"""
import argparse
import time
from pathlib import Path

import mujoco
from mujoco.studio import app as studio_app
from mujoco.studio import launch_passive, viewer_protocol

import dronescene as ds

parser = argparse.ArgumentParser()
parser.add_argument("--fog", choices=["classic", "filament"], default="filament")
parser.add_argument("--seconds", type=float, default=15.0)
parser.add_argument("--gfx", default="opengl_headless", help="opengl_headless (window, see 17.5) or web")
args = parser.parse_args()

spec = mujoco.MjSpec.from_file(str(Path(__file__).parent / "fog_corridor.xml"))
if args.fog == "filament":            # same as <custom><numeric name="filament.fog.enabled" data="1"/>...
    spec.add_numeric(name="filament.fog.enabled", data=[1])
    spec.add_numeric(name="filament.fog.color", data=[0.72, 0.76, 0.8])
    spec.add_numeric(name="filament.fog.distance", data=[1.0])       # fog starts 1 m from the camera
    spec.add_numeric(name="filament.fog.density", data=[0.08])
    spec.add_numeric(name="filament.fog.height_falloff", data=[0.0])  # same density at every height
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
ctrl = ds.ql.FlightController(model, dt=0.004)

config = viewer_protocol.ViewerConfig(title=f"Studio fog check ({args.fog})", width=1200, height=800,
                                       gfx=args.gfx, http_port=8765, private=True)
if args.gfx == "web":
    print("open http://localhost:8765 in a browser")
with launch_passive.launch(config, plugins=[studio_app.App()]) as handle:   # native or web
    start = time.time()
    while handle.is_running() and time.time() - start < args.seconds:
        tic = time.time()
        model, data = handle.sync(model, data)          # Studio's handle: always rebind
        data.ctrl[:] = ctrl.update(ds.ql.read_state(data), [0, 0, 1.5])
        mujoco.mj_step(model, data, 2)
        time.sleep(max(0.0, 0.004 - (time.time() - tic)))
print(f"Studio closed after {time.time() - start:.1f} s, drone at {data.qpos[:3].round(2)}")
