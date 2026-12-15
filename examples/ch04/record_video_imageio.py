"""Write an MP4 and a GIF with imageio (no ffmpeg on PATH needed)."""
from pathlib import Path

import imageio.v3 as iio
import mujoco

HERE = Path(__file__).parent
OUT_DIR = HERE / "output"
OUT_DIR.mkdir(exist_ok=True)
GIF_PATH = OUT_DIR / "ball_ramp.gif"

model = mujoco.MjModel.from_xml_path(str(HERE / "demo_scene.xml"))
data = mujoco.MjData(model)

FPS = 30
frames = []
with mujoco.Renderer(model, height=240, width=320) as renderer:
    while data.time < 3.0:
        mujoco.mj_step(model, data)
        if len(frames) < data.time * FPS:
            renderer.update_scene(data, camera="side")
            frames.append(renderer.render())

# MP4: imageio uses the ffmpeg binary bundled with the imageio-ffmpeg package.
iio.imwrite(OUT_DIR / "ball_ramp_imageio.mp4", frames, fps=FPS)

# GIF: every 2nd frame (15 fps); duration = milliseconds per frame, loop=0 repeats forever.
iio.imwrite(GIF_PATH, frames[::2], duration=1000 / 15, loop=0)

for path in [OUT_DIR / "ball_ramp_imageio.mp4", GIF_PATH]:
    print(f"{path.name:<22} {path.stat().st_size // 1024:5d} KiB")
