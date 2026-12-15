"""A smooth fly-around of the hovering drone with a free MjvCamera. Writes site/img/ch17/flyaround.mp4."""
import shutil

import imageio_ffmpeg
import mediapy
import mujoco
import numpy as np

import dronescene as ds
from nbrender import Shots

FPS, SECONDS = 30, 6.0


def smooth(s):
    """0 -> 1 with zero speed at both ends (smoothstep), so the camera eases in and out."""
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


model, data = ds.load_world()
ctrl = ds.ql.FlightController(model, dt=0.004)
cam = mujoco.MjvCamera()                         # type is mjCAMERA_FREE by default
frames = []
with Shots(model, height=360, width=640) as shots:
    for i in range(round(FPS * SECONDS)):
        while data.time < i / FPS:               # hover at 1.5 m between frames
            data.ctrl[:] = ctrl.update(ds.ql.read_state(data), [0, 0, 1.5])
            mujoco.mj_step(model, data, 2)
        s = smooth(i / (FPS * SECONDS - 1))      # 0 -> 1 over the clip
        cam.lookat[:] = data.body("quad").xpos
        cam.azimuth = -150 + 300 * s                          # most of a circle
        cam.elevation = -10 - 25 * np.sin(np.pi * s)          # rise to -35 deg and back
        cam.distance = 2.5 - 1.3 * np.sin(np.pi * s)          # move in to 1.2 m and out again
        frames.append(shots.rgb(data, cam))

if shutil.which("ffmpeg") is None:
    mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
mediapy.write_video(ds.IMG / "flyaround.mp4", frames, fps=FPS, codec="h264", crf=28)
mediapy.write_image(ds.IMG / "flyaround_poster.jpg", frames[len(frames) // 2])
print(f"{len(frames)} frames, {(ds.IMG / 'flyaround.mp4').stat().st_size / 1e6:.2f} MB")
