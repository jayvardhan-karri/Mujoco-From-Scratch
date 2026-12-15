"""Does fog change the physics or the rangefinder? Fly the same corridor twice - clear and foggy.

Each run flies toward the wall at x = 30 m while rendering the FPV camera every 0.1 s.
The only difference between the runs is the renderer's fog flag.
"""
from pathlib import Path

import mujoco
import numpy as np

import dronescene as ds

HERE = Path(__file__).resolve().parent
spec = mujoco.MjSpec.from_file(str(HERE / "fog_corridor.xml"))
quad = spec.body("quad")
quad.add_site(name="range_fwd", pos=[0.09, 0, 0], euler=[0, 90, 0])   # site z axis -> body x
spec.add_sensor(name="range_fwd", type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
                objtype=mujoco.mjtObj.mjOBJ_SITE, objname="range_fwd",
                intprm=[1, 0, 0])              # output "dist" (the XML default; MjSpec needs it)
model = spec.compile()
model.vis.map.fogstart, model.vis.map.fogend = 1 / model.stat.extent, 8 / model.stat.extent


def fly(fog):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
    ctrl = ds.ql.FlightController(model, dt=0.004)
    log, images = [], []
    with mujoco.Renderer(model, height=120, width=160) as renderer:
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = fog
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        for step in range(3500):                                   # 14 s of control at 250 Hz
            pos, vel, acc = ds.ql.min_jerk([0, 0, 1], [26, 0, 1.5], 13.0, data.time)
            data.ctrl[:] = ctrl.update(ds.ql.read_state(data), pos, vel, acc)
            mujoco.mj_step(model, data, 2)
            if step % 25 == 0:                                     # every 0.1 s
                renderer.update_scene(data, camera="fpv")
                images.append(renderer.render())
                log.append([data.time, data.qpos[0], data.sensor("range_fwd").data[0],
                            data.sensor("range").data[0]])
    return np.array(log), np.array(images), data.qpos.copy()


clear_log, clear_img, clear_q = fly(fog=False)
fog_log, fog_img, fog_q = fly(fog=True)

print("   t     x   forward range   down range   (clear run | foggy run)")
for row_c, row_f in list(zip(clear_log, fog_log))[::20]:
    print(f"{row_c[0]:5.1f} {row_c[1]:5.1f}   {row_c[2]:6.3f} | {row_f[2]:6.3f}    "
          f"{row_c[3]:5.3f} | {row_f[3]:5.3f}")
print("max |difference| in sensor log :", np.abs(clear_log - fog_log).max())
print("max |difference| in final qpos :", np.abs(clear_q - fog_q).max())
print("mean |difference| in FPV pixels:", np.abs(clear_img.astype(int) - fog_img).mean().round(1),
      "(0-255 scale)")

# Depth and segmentation images of one frame, with and without fog
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
mujoco.mj_forward(model, data)
for mode in ("depth", "segmentation"):
    out = []
    for fog in (False, True):
        with mujoco.Renderer(model, height=120, width=160) as renderer:
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = fog
            getattr(renderer, f"enable_{mode}_rendering")()
            renderer.update_scene(data, camera="fpv")
            out.append(renderer.render())
    print(f"{mode:12s} image identical with and without fog: {np.array_equal(*out)}")
