"""Dawn, noon and overcast: the same corridor with a different sun, sky, headlight and fog.

Writes site/img/ch17/time_of_day.png.
"""
from pathlib import Path

import mediapy
import mujoco
import numpy as np

from nbrender import label

HERE = Path(__file__).resolve().parent
LOOKS = {   # sun direction, sun colour, shadows, sky top/bottom, headlight, fog colour, fog m
    "dawn":     ([-0.8, 0.4, -0.4], [1.0, 0.62, 0.35], True, [0.95, 0.6, 0.4], [0.2, 0.2, 0.35],
                 0.3, [0.9, 0.7, 0.6], (15, 70)),
    "noon":     ([0.3, 0.2, -1.0], [0.9, 0.9, 0.85], True, [0.45, 0.65, 0.9], [0.1, 0.15, 0.25],
                 0.3, None, None),
    "overcast": ([0, 0, -1.0], [0.25, 0.25, 0.25], False, [0.7, 0.72, 0.75], [0.55, 0.57, 0.6],
                 0.6, [0.7, 0.72, 0.75], (2, 30)),
}

cam = mujoco.MjvCamera()
cam.lookat[:] = [8, 0, 1.0]
cam.distance, cam.azimuth, cam.elevation = 10.0, 20.0, -12.0
tiles = []
for name, (sun_dir, sun_rgb, shadows, sky_top, sky_bottom, head, fog_rgb, fog_m) in LOOKS.items():
    spec = mujoco.MjSpec.from_file(str(HERE / "fog_corridor.xml"))
    sun = spec.lights[0]                                  # the directional light of quadrotor.xml
    sun.dir, sun.diffuse, sun.castshadow = sun_dir, sun_rgb, shadows
    sky = next(t for t in spec.textures if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX)
    sky.rgb1, sky.rgb2 = sky_top, sky_bottom              # gradient: top colour, bottom colour
    spec.visual.headlight.ambient = [head] * 3            # soft light from the camera
    spec.visual.headlight.diffuse = [head] * 3
    if fog_rgb:
        spec.visual.rgba.fog = spec.visual.rgba.haze = fog_rgb + [1]
    model = spec.compile()
    if fog_m:
        model.vis.map.fogstart, model.vis.map.fogend = np.array(fog_m) / model.stat.extent
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("hover").id)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=270, width=480) as renderer:   # new context: new fog
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = fog_m is not None
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = fog_m is None
        renderer.update_scene(data, cam)
        img = renderer.render()
    tiles.append(label(img, name))
    print(f"{name:9s} mean colour {img.reshape(-1, 3).mean(0).round(0)}")
mediapy.write_image(HERE.parents[1] / "site" / "img" / "ch17" / "time_of_day.png", np.hstack(tiles))
