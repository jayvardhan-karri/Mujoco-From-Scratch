"""Use the attached Panda: prefixed names, keyframe reset, a short simulation and a picture."""
from pathlib import Path

import imageio
import mujoco

from arena_panda import add_panda, build_arena

PREFIX = "panda/"
arena = build_arena()
add_panda(arena, pos=[-0.15, 0, 0.4], prefix=PREFIX)
model = arena.compile()
data = mujoco.MjData(model)

try:
    model.actuator("actuator1")                       # the name from panda.xml...
except KeyError as err:
    print("KeyError:", err)                           # ...does not exist any more

mujoco.mj_resetDataKeyframe(model, data, model.key(PREFIX + "home").id)
print("red cube qpos from keyframe:", data.joint("red_cube_joint").qpos.round(3))

# Close the gripper a little and turn joint 1, using prefixed names.
data.actuator(PREFIX + "actuator1").ctrl = 0.5
data.actuator(PREFIX + "actuator8").ctrl = 100
for _ in range(1000):
    mujoco.mj_step(model, data)
print(f"{PREFIX}joint1 = {data.joint(PREFIX + 'joint1').qpos[0]:.3f} rad")
print("hand at", data.body(PREFIX + "hand").xpos.round(3))

cam = mujoco.MjvCamera()
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.25, 0, 0.6], 2.2, 150, -25
with mujoco.Renderer(model, height=360, width=480) as renderer:
    renderer.update_scene(data, camera=cam)
    out = Path(__file__).resolve().parents[2] / "site" / "img" / "ch09" / "arena_panda.png"
    imageio.imwrite(out, renderer.render())
print("saved", out.name)
