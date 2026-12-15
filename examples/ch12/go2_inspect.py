"""Lesson 12.1: inspect the Unitree Go2 quadruped from MuJoCo Menagerie."""
from pathlib import Path

import mujoco

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
model = mujoco.MjModel.from_xml_path(str(MENAGERIE / "unitree_go2" / "scene.xml"))

print(f"nq={model.nq}  nv={model.nv}  nu={model.nu}  nbody={model.nbody}  "
      f"ngeom={model.ngeom}  nkey={model.nkey}  timestep={model.opt.timestep}")

print("\nJoints (type, qpos address, range):")
type_names = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}
for j in range(model.njnt):
    jnt = model.joint(j)
    lo, hi = jnt.range
    rng = f"[{lo:+.2f}, {hi:+.2f}]" if jnt.limited[0] else "unlimited"
    print(f"  {jnt.name or '(unnamed)':16s} {type_names[int(jnt.type[0])]:5s} "
          f"qposadr={int(jnt.qposadr[0]):2d}  {rng}")

print("\nActuators (joint, ctrlrange, gain):")
for a in range(model.nu):
    act = model.actuator(a)
    joint_name = model.joint(act.trnid[0]).name
    lo, hi = act.ctrlrange
    print(f"  {act.name:9s} -> {joint_name:15s} ctrl [{lo:+6.2f}, {hi:+6.2f}]  "
          f"gain={act.gainprm[0]:.0f} biasprm={act.biasprm[:3]}")

print("\nFoot geoms:", [model.geom(n).name for n in ("FL", "FR", "RL", "RR")])
print("Sites:", [model.site(i).name for i in range(model.nsite)])
print("Total mass: %.2f kg" % model.body_subtreemass[1])

key = model.key("home")
print("\nKeyframe 'home': base z =", key.qpos[2])
print("  leg qpos =", key.qpos[7:].round(2))
print("  ctrl     =", key.ctrl.round(2))
