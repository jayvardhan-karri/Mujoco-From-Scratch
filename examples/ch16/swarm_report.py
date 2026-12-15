"""Lesson 16.8: plots and a 4 x 4 video grid from runs/swarm_results.npz (written by drone_swarm.py).

CPU only: the video re-renders 16 of the 4096 worlds from their recorded qpos with mujoco.Renderer.
Writes site/img/ch16/swarm_stats.png, swarm_error.png, swarm_grid.mp4 (+ poster).
"""
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import gpu_utils as gu

r = np.load(Path(__file__).resolve().parent / "runs" / "swarm_results.npz")
t, settle, success, final_err = r["t"], r["settle_time"], r["success"], r["final_err"]
plt = gu.plot_style()

# ---------------------------------------------------------------- error over time, all worlds
fig, ax = plt.subplots(figsize=(7.5, 3.4))
for curve, label in zip(r["err_pct"], ("median", "90 %", "99 %", "worst world")):
    ax.plot(t, curve, label=label)
ax.axhline(0.10, color="#666666", ls="--", lw=1)
ax.set_yscale("log")
ax.set_xlabel("time [s]")
ax.set_ylabel("distance to target [m]")
ax.legend(ncol=4, loc="upper right")
fig.savefig(gu.IMG / "swarm_error.png")

# ---------------------------------------------------------------- distributions and causes
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
axes[0].hist(settle[success], bins=40, color="#257de0")
axes[0].set_xlabel("settling time [s]")
axes[0].set_ylabel("worlds")
axes[1].hist(np.maximum(final_err, 1e-4), bins=np.logspace(-4, 0.5, 40), color="#00b894")
axes[1].set_xscale("log")
axes[1].axvline(0.10, color="#666666", ls="--", lw=1)
axes[1].set_xlabel("final distance to target [m]")
sc = axes[2].scatter(r["thrust_needed"], np.minimum(settle, 8.5), c=r["wind_speed"], s=3, cmap="viridis")
axes[2].set_xlabel("hover thrust needed / nominal")
axes[2].set_ylabel("settling time [s] (8.5 = never)")
fig.colorbar(sc, ax=axes[2], label="wind [m/s]")
fig.tight_layout()
fig.savefig(gu.IMG / "swarm_stats.png")

# ---------------------------------------------------------------- video: 12 random worlds + the 4 worst
mjm = mujoco.MjModel.from_xml_path(str(gu.QUAD_XML))
mjd = mujoco.MjData(mjm)
worlds = list(r["video_worlds"])                         # 12 random worlds + the 4 worst
W, H = 240, 180
renderer = mujoco.Renderer(mjm, height=H, width=W)
font = ImageFont.load_default(size=13)
opt = mujoco.MjvOption()
opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
cams = []
for w in worlds:                         # one camera per world, looking across the flight direction
    cam = mujoco.MjvCamera()
    tgt = r["target"][w]
    cam.distance, cam.elevation = 1.6, -12
    cam.azimuth = np.degrees(np.arctan2(tgt[1], tgt[0])) - 90
    cams.append(cam)

writer = imageio.get_writer(gu.IMG / "swarm_grid.mp4", fps=25, codec="libx264", quality=None,
                            ffmpeg_params=["-crf", "30", "-preset", "slow"], pixelformat="yuv420p",
                            macro_block_size=8)
for i, qpos in enumerate(r["frames_qpos"]):              # (16, nq): the 16 video worlds
    tiles = []
    for k, (w, cam) in enumerate(zip(worlds, cams)):
        mjd.qpos[:] = qpos[k]
        mujoco.mj_forward(mjm, mjd)
        cam.lookat[:] = 0.5 * (qpos[k, :3] + r["target"][w])   # midway between drone and target
        cam.distance = 1.2 + 0.8 * np.linalg.norm(qpos[k, :3] - r["target"][w])
        renderer.update_scene(mjd, camera=cam, scene_option=opt)
        scn = renderer.scene                               # add the target as a green ball
        if scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.07, 0, 0],
                                r["target"][w], np.eye(3).flatten(), [0.1, 0.9, 0.2, 0.8])
            scn.ngeom += 1
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        status = "OK" if success[w] else "FAIL"
        draw.text((4, 3), f"#{w} thrust x{r['thrust_needed'][w]:.2f} wind {r['wind_speed'][w]:.0f} {status}",
                  fill=(255, 255, 255), font=font)
        tiles.append(np.asarray(img))
    frame = gu.tile(tiles, ncol=4)
    writer.append_data(frame)
    if i == 75:
        Image.fromarray(frame).resize((640, 480), Image.LANCZOS).save(gu.IMG / "swarm_grid_poster.png")
writer.close()
size = (gu.IMG / "swarm_grid.mp4").stat().st_size / 1e6
print(f"video: {len(r['frames_qpos'])} frames of {4 * W}x{4 * H}, {size:.2f} MB; worlds {[int(w) for w in worlds]}")
