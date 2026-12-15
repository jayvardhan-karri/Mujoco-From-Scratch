"""Build a table-top arena with MjSpec and attach the Menagerie Panda to it."""
from pathlib import Path

import mujoco

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
BOX = mujoco.mjtGeom.mjGEOM_BOX


def build_arena():
    """Floor, light, a table (top at z = 0.4 m) and two cubes. Returns an MjSpec."""
    spec = mujoco.MjSpec()
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST   # what Menagerie uses
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.3, 0.5, 0.7], rgb2=[0, 0, 0], width=512, height=512)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], width=300, height=300)
    spec.add_material(name="grid", textures=["", "grid"], texrepeat=[8, 8])
    world = spec.worldbody
    world.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1],
                   material="grid")
    world.add_geom(name="table", type=BOX, pos=[0.35, 0, 0.2], size=[0.6, 0.45, 0.2],
                   rgba=[0.55, 0.4, 0.3, 1])
    for name, y, rgba in [("red_cube", -0.15, [0.9, 0.2, 0.2, 1]),
                          ("blue_cube", 0.15, [0.2, 0.3, 0.9, 1])]:
        cube = world.add_body(name=name, pos=[0.55, y, 0.42])
        cube.add_freejoint(name=name + "_joint")
        cube.add_geom(type=BOX, size=[0.02, 0.02, 0.02], rgba=rgba, mass=0.1)
    return spec


def add_panda(arena, pos, prefix="panda/"):
    """Load panda.xml and attach it to the arena at `pos`, with a name prefix."""
    panda = mujoco.MjSpec.from_file(str(MENAGERIE / "franka_emika_panda" / "panda.xml"))
    mount = arena.worldbody.add_frame(pos=pos)          # where the robot's base goes
    arena.attach(panda, prefix=prefix, frame=mount)


if __name__ == "__main__":
    arena = build_arena()
    add_panda(arena, pos=[-0.15, 0, 0.4])               # base sits on the table top
    model = arena.compile()
    print("bodies   :", [model.body(i).name for i in range(model.nbody)])
    print("actuators:", [model.actuator(i).name for i in range(model.nu)])
    print("keyframes:", [model.key(i).name for i in range(model.nkey)])
    print("nq =", model.nq, "(7 arm + 2 fingers + 2 cubes x 7)")
