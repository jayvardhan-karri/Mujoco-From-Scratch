from pathlib import Path

import mujoco

HERE = Path(__file__).parent
MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"


def names(model, kind, count):
    """List the names of all objects of one kind ('' if an object has no name)."""
    return [getattr(model, kind)(i).name for i in range(count)]   # e.g. model.body(i).name


def summarize(model):
    """Print a short overview of a compiled model."""
    print(f"timestep {model.opt.timestep} s, integrator "
          f"{mujoco.mjtIntegrator(model.opt.integrator).name}")
    print(f"nq={model.nq} nv={model.nv} nu={model.nu} nbody={model.nbody} "
          f"ngeom={model.ngeom} nsite={model.nsite} nsensor={model.nsensor} nkey={model.nkey}")
    print("bodies:   ", names(model, "body", model.nbody))
    print("joints:   ")
    for j in range(model.njnt):
        jtype = mujoco.mjtJoint(model.jnt_type[j]).name.removeprefix("mjJNT_").lower()
        print(f"    {model.joint(j).name or '(unnamed)':12s} {jtype:6s} "
              f"qpos[{model.jnt_qposadr[j]}...]  qvel[{model.jnt_dofadr[j]}...]")
    print("actuators:", names(model, "actuator", model.nu))
    print("sensors:  ", names(model, "sensor", model.nsensor))
    print("keyframes:", names(model, "key", model.nkey))
    print(f"total mass {model.body_subtreemass[0]:.3f} kg")


print("=== double_pendulum.xml")
summarize(mujoco.MjModel.from_xml_path(str(HERE / "double_pendulum.xml")))
print("\n=== Skydio X2 (Menagerie)")
summarize(mujoco.MjModel.from_xml_path(str(MENAGERIE / "skydio_x2" / "scene.xml")))
