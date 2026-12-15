"""Exercise 17.3: a 6 s video of the FPV camera, colour and colour-mapped depth side by side."""
import shutil

import imageio_ffmpeg
import matplotlib
import mediapy
import mujoco
import numpy as np

import dronescene as ds
from nbrender import Shots, label

FPS, NEAR, FAR = 20, 0.3, 8.0
TURBO = (matplotlib.colormaps["turbo"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)

model, data = ds.load_world()
pilot = ds.Autopilot(model)
clean = mujoco.MjvOption()
clean.geomgroup[1] = False                                     # no propellers in front of the lens
clean.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False       # no ray in the depth image
frames = []
with Shots(model, height=180, width=240) as shots:
    while data.time < 9.0:
        pilot.step(model, data)
        if data.time >= 3.0 and len(frames) < (data.time - 3.0) * FPS:
            depth = shots.depth(data, "fpv", clean)
            x = (FAR - np.clip(depth, NEAR, FAR)) / (FAR - NEAR)   # same colours in every frame
            depth_rgb = TURBO[(x * 255).astype(np.uint8)]
            depth_rgb[depth >= FAR] = 0
            frames.append(np.hstack([label(shots.rgb(data, "fpv", clean), "fpv"),
                                     label(depth_rgb, f"depth {NEAR}-{FAR:.0f} m")]))
if shutil.which("ffmpeg") is None:
    mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
mediapy.write_video(ds.IMG / "ex_depth_video.mp4", frames, fps=FPS, codec="h264", crf=30)
print(f"{len(frames)} frames of {frames[0].shape}, "
      f"{(ds.IMG / 'ex_depth_video.mp4').stat().st_size / 1e3:.0f} kB")
