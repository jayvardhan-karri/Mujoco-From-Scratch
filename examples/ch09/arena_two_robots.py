"""Two robots, one arena: the Panda plus a UR5e wearing a Robotiq 2F-85 gripper."""
from pathlib import Path

import imageio
import mujoco

from arena_panda import MENAGERIE, add_panda, build_arena

arena = build_arena()
add_panda(arena, pos=[-0.15, 0, 0.4], prefix="panda/")

# 1) Put the gripper on the UR5e's flange: attach at the site named "attachment_site".
ur5e = mujoco.MjSpec.from_file(str(MENAGERIE / "universal_robots_ur5e" / "ur5e.xml"))
gripper = mujoco.MjSpec.from_file(str(MENAGERIE / "robotiq_2f85" / "2f85.xml"))
# The 2F-85 asks for <option cone="elliptic" impratio="10"/>. Options are global, and on
# attach the PARENT's options win, so copy them into every parent ourselves.
for parent in (ur5e, arena):
    parent.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    parent.option.impratio = 10
ur5e.attach(gripper, prefix="gripper/", site=ur5e.site("attachment_site"))

# 2) Put the UR5e (now with gripper) on the far end of the table, facing the Panda.
mount = arena.worldbody.add_frame(pos=[0.85, 0, 0.4], quat=[0, 0, 0, 1])  # 180 deg about z
arena.attach(ur5e, prefix="ur5e/", frame=mount)

model = arena.compile()
data = mujoco.MjData(model)
print("cone:", mujoco.mjtCone(model.opt.cone).name, " impratio:", model.opt.impratio)
print("keyframes:", [model.key(i).name for i in range(model.nkey)])
print("actuators:", [model.actuator(i).name for i in range(model.nu)])


def apply_key(model, data, key_name, prefix):
    """Copy a keyframe's qpos/ctrl, but only for joints/actuators whose name starts with prefix."""
    key = model.key(key_name)
    for j in range(model.njnt):
        if model.joint(j).name.startswith(prefix):
            adr, n = model.jnt_qposadr[j], len(data.joint(j).qpos)
            data.qpos[adr:adr + n] = key.qpos[adr:adr + n]
    for a in range(model.nu):
        if model.actuator(a).name.startswith(prefix):
            data.ctrl[a] = key.ctrl[a]


apply_key(model, data, "panda/home", "panda/")
apply_key(model, data, "ur5e/home", "ur5e/")
data.ctrl[model.actuator("ur5e/gripper/fingers_actuator").id] = 200   # close the 2F-85
for _ in range(1000):
    mujoco.mj_step(model, data)
print("ur5e/gripper pinch site at", data.site("ur5e/gripper/pinch").xpos.round(3))

cam = mujoco.MjvCamera()
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.35, 0, 0.6], 2.6, 120, -25
with mujoco.Renderer(model, height=360, width=480) as renderer:
    renderer.update_scene(data, camera=cam)
    out = Path(__file__).resolve().parents[2] / "site" / "img" / "ch09" / "arena_two_robots.png"
    imageio.imwrite(out, renderer.render())
print("saved", out.name)
