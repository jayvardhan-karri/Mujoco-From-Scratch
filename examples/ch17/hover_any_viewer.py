"""The same hovering drone shown four ways. Compare who owns the loop in each branch.

  python hover_any_viewer.py                      notebook style: no window, pictures only
  python hover_any_viewer.py --viewer classic     mujoco.viewer passive window
  python hover_any_viewer.py --viewer studio      MuJoCo Studio window (lessons 17.5-17.7)
  python hover_any_viewer.py --viewer web         MuJoCo Studio in your browser (lesson 17.8)
Every window closes by itself after --seconds.
"""
import argparse
import time

import mujoco

import dronescene as ds

parser = argparse.ArgumentParser()
parser.add_argument("--viewer", choices=["notebook", "classic", "studio", "web"], default="notebook")
parser.add_argument("--seconds", type=float, default=10.0)
args = parser.parse_args()

model, data = ds.load_world()
ctrl = ds.ql.FlightController(model, dt=0.004)


def control_step(model, data):
    """YOUR code: read sensors, compute thrusts, step 4 ms. Identical in every branch."""
    data.ctrl[:] = ctrl.update(ds.ql.read_state(data), [0, 0, 1.5])
    mujoco.mj_step(model, data, 2)


start = time.time()
if args.viewer == "notebook":                  # no window: you step, you take pictures
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        frames = []
        while data.time < args.seconds:
            control_step(model, data)
            if len(frames) < data.time * 10:   # 10 pictures per simulated second
                renderer.update_scene(data, camera="chase")
                frames.append(renderer.render())
    print(f"notebook: {len(frames)} frames of {frames[0].shape} in {time.time() - start:.1f} s wall time")

elif args.viewer == "classic":                 # a window on its own thread; you step and sync()
    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running() and time.time() - start < args.seconds:
            tic = time.time()
            control_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, 0.004 - (time.time() - tic)))
    ds.wait_for_viewer()

else:                                          # Studio: you step; handle.sync() swaps model/data
    from mujoco.studio import app as studio_app
    from mujoco.studio import launch_passive, viewer_protocol
    config = viewer_protocol.ViewerConfig(title="Hover", private=True,
                                          gfx="web" if args.viewer == "web" else "opengl_headless")
    with launch_passive.launch(config, plugins=[studio_app.App()]) as handle:
        while handle.is_running() and time.time() - start < args.seconds:
            tic = time.time()
            model, data = handle.sync(model, data)          # always rebind (lesson 17.5)
            control_step(model, data)
            time.sleep(max(0.0, 0.004 - (time.time() - tic)))

print(f"{args.viewer}: drone at {data.qpos[:3].round(3)} after {data.time:.1f} s of simulation")
