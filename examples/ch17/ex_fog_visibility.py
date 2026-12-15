"""Exercise 17.4: from how far away can the FPV camera still see the wall in fog? And the rangefinder?

The drone is placed (not flown) at several distances in front of the wall at x = 29.8 m.
"Visible" = the wall pixels differ from the fog colour by at least 10 grey levels on average.
"""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
spec = mujoco.MjSpec.from_file(str(HERE / "fog_corridor.xml"))
spec.body("quad").add_site(name="range_fwd", pos=[0.09, 0, 0], euler=[0, 90, 0])
spec.add_sensor(name="range_fwd", type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
                objtype=mujoco.mjtObj.mjOBJ_SITE, objname="range_fwd", intprm=[1, 0, 0])
model = spec.compile()
model.vis.map.fogstart, model.vis.map.fogend = 3 / model.stat.extent, 25 / model.stat.extent
data = mujoco.MjData(model)
wall = model.geom("wall").id
fog_rgb = 255 * model.vis.rgba.fog[:3]

print(" distance  wall pixels  difference from fog  visible?  rangefinder")
with mujoco.Renderer(model, height=120, width=160) as renderer:
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    for distance in [2, 5, 10, 15, 20, 22, 24, 26]:
        data.qpos[:7] = [29.8 - distance, 0, 1.5, 1, 0, 0, 0]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="fpv")
        rgb = renderer.render().astype(float)
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="fpv")
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
        mask = (seg[:, :, 0] == wall) & (seg[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
        diff = np.abs(rgb[mask] - fog_rgb).mean() if mask.any() else 0.0
        print(f"{distance:6.0f} m  {mask.sum():8d}  {diff:14.1f}        {'yes' if diff >= 10 else 'NO '}"
              f"      {data.sensor('range_fwd').data[0]:6.2f} m")
