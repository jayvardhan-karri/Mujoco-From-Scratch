"""Chapter 4 quiz solution: a chase-camera video of the ball rolling down the ramp."""
import shutil
from pathlib import Path

import imageio_ffmpeg
import mediapy
import mujoco

HERE = Path(__file__).parent
IMG_DIR = HERE.parents[1] / "site" / "img" / "ch04"
FPS, DURATION = 30, 3.0

if shutil.which("ffmpeg") is None:
    mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)

cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid = model.body("ball").id
cam.distance, cam.azimuth, cam.elevation = 1.5, 60, -20

frames = []
with mujoco.Renderer(model, height=270, width=480) as renderer:
    while data.time < DURATION:
        mujoco.mj_step(model, data)
        if len(frames) < data.time * FPS:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())

mediapy.write_video(IMG_DIR / "exercise_chase.mp4", frames, fps=FPS)
mediapy.write_image(IMG_DIR / "exercise_chase_poster.png", frames[40])
size_kib = (IMG_DIR / "exercise_chase.mp4").stat().st_size // 1024
print(f"{len(frames)} frames, {len(frames) / FPS:.1f} s of video, {size_kib} KiB")
