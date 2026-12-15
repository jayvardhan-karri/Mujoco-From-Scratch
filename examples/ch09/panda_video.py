"""Render the Panda pose cycle to an MP4 video and a 4-frame filmstrip image."""
from pathlib import Path

import imageio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "franka_emika_panda" / "scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)

HOME = model.key("home").qpos[:7].copy()
POSES = [(np.array([0.8, 0.4, 0.0, -1.8, 0.0, 2.2, 0.0]), 255),
         (np.array([0.8, 0.6, 0.0, -1.9, 0.0, 2.5, 0.0]), 0),
         (np.array([-0.8, 0.3, 0.0, -2.2, 0.0, 2.5, -1.5]), 0),
         (HOME, 255)]
SEGMENT_T, FPS = 2.0, 30


def min_jerk(q_start, q_end, t, T):
    s = np.clip(t / T, 0.0, 1.0)
    return q_start + (q_end - q_start) * (10 * s**3 - 15 * s**4 + 6 * s**5)


cam = mujoco.MjvCamera()
cam.lookat[:] = [0.3, 0.0, 0.4]
cam.distance, cam.azimuth, cam.elevation = 1.6, 140, -20

frames = []
with mujoco.Renderer(model, height=352, width=480) as renderer:  # multiples of 16 suit codecs
    q_start = HOME
    for q_goal, grip in POSES:
        t0 = data.time
        while data.time - t0 < SEGMENT_T:
            data.ctrl[:7] = min_jerk(q_start, q_goal, data.time - t0, SEGMENT_T)
            data.ctrl[7] = grip
            mujoco.mj_step(model, data)
            if len(frames) < data.time * FPS:          # grab a frame every 1/30 s
                renderer.update_scene(data, camera=cam)
                frames.append(renderer.render())
        q_start = q_goal

video = ROOT / "site" / "img" / "ch09" / "panda_poses.mp4"
imageio.mimsave(video, frames, fps=FPS)
strip = np.concatenate([frames[i][:, 80:400] for i in (0, 60, 120, 180)], axis=1)
imageio.imwrite(ROOT / "site" / "img" / "ch09" / "panda_filmstrip.png", strip[::2, ::2])
print(f"{len(frames)} frames, video {video.stat().st_size // 1024} KB")
