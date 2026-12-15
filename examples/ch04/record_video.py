"""Record the ball rolling down the ramp as an MP4 (physics 500 Hz, video 30 fps)."""
import shutil
from pathlib import Path

import imageio_ffmpeg
import mediapy
import mujoco

HERE = Path(__file__).parent
IMG_DIR = HERE.parents[1] / "site" / "img" / "ch04"

DURATION = 4.0   # seconds of simulated time
FPS = 30         # video frames per second

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)

# mediapy calls an 'ffmpeg' program. If none is on PATH, use the copy that
# ships with the imageio-ffmpeg package.
if shutil.which("ffmpeg") is None:
    mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

frames = []
with mujoco.Renderer(model, height=360, width=640) as renderer:
    while data.time < DURATION:
        mujoco.mj_step(model, data)
        # Grab a frame only when the video is "due" for one.
        if len(frames) < data.time * FPS:
            renderer.update_scene(data, camera="overview")
            frames.append(renderer.render())

print(f"{len(frames)} frames for {data.time:.2f} s of simulation "
      f"({round(DURATION / model.opt.timestep)} physics steps)")

mediapy.write_video(IMG_DIR / "ball_ramp.mp4", frames, fps=FPS)
mediapy.write_image(IMG_DIR / "ball_ramp_poster.png", frames[45])   # frame at 1.5 s
print("video size:", (IMG_DIR / "ball_ramp.mp4").stat().st_size // 1024, "KiB")
