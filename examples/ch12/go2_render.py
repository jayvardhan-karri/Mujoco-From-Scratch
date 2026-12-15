"""Lesson 12.1: render the Go2 in its 'home' pose from two viewpoints."""
from pathlib import Path

import mujoco
from PIL import Image

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
OUT = Path(__file__).resolve().parents[2] / "site" / "img" / "ch12"
OUT.mkdir(parents=True, exist_ok=True)

model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "unitree_go2" / "scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_forward(model, data)

cam = mujoco.MjvCamera()
cam.lookat[:] = data.body("base").xpos
cam.lookat[2] = 0.18

with mujoco.Renderer(model, height=420, width=640) as renderer:
    # 1) three-quarter view, normal appearance
    cam.distance, cam.azimuth, cam.elevation = 1.1, 135, -20
    renderer.update_scene(data, camera=cam)
    Image.fromarray(renderer.render()).save(OUT / "go2_home.png")

    # 2) see-through robot with one arrow per hinge axis:
    #    red = hip abduction (x axis), green = hip/thigh (y), blue = knee/calf (y)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = 1  # floor
    opt.geomgroup[3] = 1  # simple collision shapes: easier to see the arrows through
    cam.distance, cam.azimuth, cam.elevation = 1.0, 150, -22
    renderer.update_scene(data, camera=cam, scene_option=opt)
    colors = {"hip": [1, 0.2, 0.2, 1], "thigh": [0.2, 0.9, 0.2, 1], "calf": [0.3, 0.5, 1, 1]}
    scn = renderer.scene
    for j in range(1, model.njnt):  # skip the free joint (index 0)
        name = model.joint(j).name            # e.g. "FL_thigh_joint"
        part = name.split("_")[1]             # "hip", "thigh" or "calf"
        start = data.xanchor[j]
        end = start + 0.16 * data.xaxis[j]
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, [0, 0, 0], [0, 0, 0],
                            [0, 0, 0, 1, 0, 0, 0, 1, 0], colors[part])
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.014, start, end)
        scn.ngeom += 1
    Image.fromarray(renderer.render()).save(OUT / "go2_joint_axes.png")

    # 3) the collision geometry the physics actually uses (geom group 3)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = 1  # the floor lives in group 0
    opt.geomgroup[3] = 1  # Go2 collision geoms
    cam.distance, cam.azimuth, cam.elevation = 1.1, 135, -20
    renderer.update_scene(data, camera=cam, scene_option=opt)
    Image.fromarray(renderer.render()).save(OUT / "go2_collision.png")

print("saved:", sorted(p.name for p in OUT.glob("go2_*.png")))
