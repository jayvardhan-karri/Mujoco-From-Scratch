"""Print a readable report of any MuJoCo model: bodies, joints, actuators, sensors...

Usage (from the project root):
    .venv\\Scripts\\python.exe examples\\ch09\\inspect_model.py                 (Franka Panda)
    .venv\\Scripts\\python.exe examples\\ch09\\inspect_model.py path\\to\\model.xml

You can also import it:  from inspect_model import inspect_model
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
OBJ = mujoco.mjtObj


def name_of(model, objtype, objid):
    """Name of an object, or '#id' if it has no name."""
    name = mujoco.mj_id2name(model, objtype, objid)
    return name if name else f"#{objid}"


def actuator_kind(model, i):
    """Guess the actuator 'shortcut' type from its gain and bias parameters."""
    gain = model.actuator_gainprm[i]
    bias = model.actuator_biasprm[i]
    gaintype = mujoco.mjtGain(model.actuator_gaintype[i])
    biastype = mujoco.mjtBias(model.actuator_biastype[i])
    if gaintype == mujoco.mjtGain.mjGAIN_FIXED and biastype == mujoco.mjtBias.mjBIAS_NONE:
        return f"motor (force = {gain[0]:g} * ctrl)"
    if gaintype == mujoco.mjtGain.mjGAIN_FIXED and biastype == mujoco.mjtBias.mjBIAS_AFFINE:
        kp, kv = -bias[1], -bias[2]
        if kp > 0:
            scaled = "" if np.isclose(gain[0], kp) else f", ctrl scale {gain[0] / kp:.4g}"
            return f"position servo (kp={kp:g}, kv={kv:g}{scaled})"
        if kv > 0:
            return f"velocity servo (kv={kv:g})"
    return f"other (gain {gaintype.name}, bias {biastype.name})"


def actuator_target(model, i):
    """What the actuator pushes on: a joint, a tendon, a site..."""
    trntype = mujoco.mjtTrn(model.actuator_trntype[i])
    target_id = model.actuator_trnid[i, 0]
    objtype = {mujoco.mjtTrn.mjTRN_JOINT: OBJ.mjOBJ_JOINT,
               mujoco.mjtTrn.mjTRN_JOINTINPARENT: OBJ.mjOBJ_JOINT,
               mujoco.mjtTrn.mjTRN_TENDON: OBJ.mjOBJ_TENDON,
               mujoco.mjtTrn.mjTRN_SITE: OBJ.mjOBJ_SITE,
               mujoco.mjtTrn.mjTRN_BODY: OBJ.mjOBJ_BODY}.get(trntype)
    kind = trntype.name.replace("mjTRN_", "").lower()
    if objtype is None:
        return kind
    return f"{kind} '{name_of(model, objtype, target_id)}'"


def print_body_tree(model, body_id=0, depth=0):
    """Recursively print a body and its children, with mass and joints."""
    joints = [name_of(model, OBJ.mjOBJ_JOINT, j)
              for j in range(model.njnt) if model.jnt_bodyid[j] == body_id]
    joint_txt = f"  joints: {', '.join(joints)}" if joints else ""
    mass = model.body_mass[body_id]
    print(f"{'  ' * depth}{name_of(model, OBJ.mjOBJ_BODY, body_id)}"
          f"  ({mass:.3f} kg){joint_txt}")
    for child in range(1, model.nbody):
        if model.body_parentid[child] == body_id and child != body_id:
            print_body_tree(model, child, depth + 1)


def inspect_model(model):
    print(f"=== sizes: nbody={model.nbody} njnt={model.njnt} nq={model.nq} nv={model.nv} "
          f"nu={model.nu} nsensor={model.nsensor} nsite={model.nsite} ncam={model.ncam} "
          f"nkey={model.nkey}")
    print(f"timestep={model.opt.timestep} s, integrator="
          f"{mujoco.mjtIntegrator(model.opt.integrator).name}")
    print(f"total mass = {mujoco.mj_getTotalmass(model):.3f} kg")

    print("\n=== body tree (mass of each body)")
    print_body_tree(model)

    print("\n=== joints")
    for j in range(model.njnt):
        jtype = mujoco.mjtJoint(model.jnt_type[j]).name.replace("mjJNT_", "").lower()
        rng = (f"[{model.jnt_range[j, 0]:+.4f}, {model.jnt_range[j, 1]:+.4f}]"
               if model.jnt_limited[j] else "unlimited")
        print(f"{j:2d} {name_of(model, OBJ.mjOBJ_JOINT, j):24s} {jtype:6s} range {rng}"
              f"  qposadr={model.jnt_qposadr[j]} dofadr={model.jnt_dofadr[j]}")

    print("\n=== actuators")
    for i in range(model.nu):
        lo, hi = model.actuator_ctrlrange[i]
        print(f"{i:2d} {name_of(model, OBJ.mjOBJ_ACTUATOR, i):16s} -> {actuator_target(model, i)}")
        print(f"     {actuator_kind(model, i)}; ctrlrange [{lo:g}, {hi:g}]"
              + (f"; forcerange {model.actuator_forcerange[i].tolist()}"
                 if model.actuator_forcelimited[i] else ""))

    print("\n=== sensors")
    for s in range(model.nsensor):
        stype = mujoco.mjtSensor(model.sensor_type[s]).name.replace("mjSENS_", "").lower()
        print(f"{s:2d} {name_of(model, OBJ.mjOBJ_SENSOR, s):24s} {stype} (dim {model.sensor_dim[s]})")
    if model.nsensor == 0:
        print("(none)")

    print("\n=== sites")
    for s in range(model.nsite):
        body = name_of(model, OBJ.mjOBJ_BODY, model.site_bodyid[s])
        print(f"{s:2d} {name_of(model, OBJ.mjOBJ_SITE, s):24s} on body '{body}'")
    if model.nsite == 0:
        print("(none)")

    print("\n=== cameras")
    for c in range(model.ncam):
        print(f"{c:2d} {name_of(model, OBJ.mjOBJ_CAMERA, c)}")
    if model.ncam == 0:
        print("(none)")

    print("\n=== keyframes")
    for k in range(model.nkey):
        print(f"{k:2d} '{name_of(model, OBJ.mjOBJ_KEY, k)}' qpos={np.round(model.key_qpos[k], 4).tolist()}")
    if model.nkey == 0:
        print("(none)")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else MENAGERIE / "franka_emika_panda" / "panda.xml"
    print(f"Model file: {path.name}")
    inspect_model(mujoco.MjModel.from_xml_path(str(path)))
