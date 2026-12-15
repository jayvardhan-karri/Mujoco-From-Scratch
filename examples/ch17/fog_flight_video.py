"""The drone flies into fog: FPV camera clear (left) vs foggy (right), with the forward range reading.

Writes site/img/ch17/fog_flight.mp4 and a poster frame.
"""
import shutil
from pathlib import Path

import imageio_ffmpeg
import mediapy
import mujoco
import numpy as np

import dronescene as ds
from nbrender import label

HERE = Path(__file__).resolve().parent
FPS = 20

spec = mujoco.MjSpec.from_file(str(HERE / "fog_corridor.xml"))
spec.body("quad").add_site(name="range_fwd", pos=[0.09, 0, 0], euler=[0, 90, 0])
spec.add_sensor(name="range_fwd", type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
                objtype=mujoco.mjtObj.mjOBJ_SITE, objname="range_fwd", intprm=[1, 0, 0])
model = spec.compile()
model.vis.map.fogstart, model.vis.map.fogend = 1 / model.stat.extent, 12 / model.stat.extent
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
ctrl = ds.ql.FlightController(model, dt=0.004)
no_props = mujoco.MjvOption()
no_props.geomgroup[1] = False

clear = mujoco.Renderer(model, height=180, width=320)
foggy = mujoco.Renderer(model, height=180, width=320)
for r, fog in ((clear, False), (foggy, True)):
    r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = fog
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
frames = []
while data.time < 14.0:
    pos, vel, acc = ds.ql.min_jerk([0, 0, 1], [27, 0, 1.5], 13.0, data.time)
    data.ctrl[:] = ctrl.update(ds.ql.read_state(data), pos, vel, acc)
    mujoco.mj_step(model, data, 2)
    if len(frames) < data.time * FPS:
        tiles = []
        for r, name in ((clear, "clear"), (foggy, "fog 1-12 m")):
            r.update_scene(data, camera="fpv", scene_option=no_props)
            tiles.append(label(r.render(), f"{name}   range {data.sensor('range_fwd').data[0]:5.2f} m"))
        frames.append(np.hstack(tiles))
clear.close()
foggy.close()

if shutil.which("ffmpeg") is None:
    mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
out = HERE.parents[1] / "site" / "img" / "ch17" / "fog_flight.mp4"
mediapy.write_video(out, frames, fps=FPS, codec="h264", crf=28)
mediapy.write_image(out.with_name("fog_flight_poster.jpg"), frames[len(frames) // 2])
print(f"{len(frames)} frames, {out.stat().st_size / 1e6:.2f} MB, final x = {data.qpos[0]:.2f} m")
