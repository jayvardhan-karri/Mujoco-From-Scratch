# %% [markdown]
# # Notebook tour: the chapter-17 drone without a window
# Lesson 17.3. Each "# %%" line starts a cell: VS Code and Jupyter can run them one by one,
# and `python notebook_tour.py` runs them all. notebook_tour.ipynb has the same cells.
# Open it from examples/ch17 (the folder with dronescene.py and nbrender.py).

# %%
# On Colab or a headless Linux box, pick the OpenGL backend BEFORE importing mujoco:
# import os; os.environ["MUJOCO_GL"] = "egl"
import shutil

import imageio_ffmpeg
import mediapy
import mujoco
import numpy as np

import dronescene as ds
from nbrender import Shots

model, data = ds.load_world()
pilot = ds.Autopilot(model)
while data.time < 7.0:
    pilot.step(model, data)
shots = Shots(model, height=240, width=320)      # one Renderer for the whole notebook
if shutil.which("ffmpeg") is None:               # show_video needs ffmpeg
    mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
print(f"t = {data.time:.2f} s, drone at {data.body('quad').xpos.round(2)}")

# %%
mediapy.show_image(shots.grid(data, ["fpv", "down", "chase", "side"], cols=2))

# %%
opt = mujoco.MjvOption()
opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
opt.frame = mujoco.mjtFrame.mjFRAME_BODY
mediapy.show_images([shots.rgb(data, "chase"), shots.rgb(data, "chase", opt)],
                    titles=["default", "transparent + body frames"])

# %%
depth = shots.depth(data, "chase")
mediapy.show_image(np.clip(depth, 1, 10), cmap="turbo_r", vmin=1, vmax=10)   # near = red

# %%
cam = mujoco.MjvCamera()
frames = []
for i in range(60):                              # 2 s at 30 fps, orbiting while it flies
    while data.time < 7.0 + i / 30:
        pilot.step(model, data)
    cam.lookat[:] = data.body("quad").xpos
    cam.distance, cam.elevation, cam.azimuth = 2.5, -20, 3 * i
    frames.append(shots.rgb(data, cam))
mediapy.show_video(frames, fps=30)

# %%
shots.close()                                    # free the OpenGL context when you are done
print(f"{len(frames)} video frames, last one {frames[-1].shape}")
