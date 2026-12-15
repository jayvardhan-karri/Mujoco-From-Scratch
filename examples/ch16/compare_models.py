"""Lesson 16.2: what changes between a Menagerie robot and its GPU-friendly "_mjx" variant?

    python examples/ch16/compare_models.py            # Go2, G1 and Panda, side by side
    python examples/ch16/compare_models.py --diff go2 # also print the key lines of the XML diff

Loads both scenes (robot + floor), prints a table of everything that matters for GPU speed, and
optionally the lines of the robot XML diff that touch collisions, solver options or actuators.
"""
import argparse
import difflib
import re
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

import gpulib  # examples/ch16/gpulib.py

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
#        name     folder                normal scene   mjx scene         normal robot   mjx robot
PAIRS = {"go2":   ("unitree_go2",        "scene.xml",   "scene_mjx.xml",  "go2.xml",     "go2_mjx.xml"),
         "g1":    ("unitree_g1",         "scene.xml",   "scene_mjx.xml",  "g1.xml",      "g1_mjx.xml"),
         "panda": ("franka_emika_panda", "scene.xml",   "mjx_scene.xml",  "panda.xml",   "mjx_panda.xml")}
KEYWORDS = re.compile(r"<option|<flag|iterations|cone|contype|conaffinity|condim|<pair|<exclude|"
                      r"class=\"collision|default class=\"(collision|visual|foot)|<motor|<position|<general|"
                      r"type=\"(mesh|box|sphere|capsule|cylinder)\"|max_contact")


def enum_name(enum, value):
    return enum(int(value)).name.split("_", 1)[1].lower()


def counts(items):
    """Counter -> 'a x3, b x1' (most common first)."""
    return ", ".join(f"{k} x{n}" for k, n in Counter(items).most_common())


def max_contacts(m, nstep=500):
    """Most contacts / constraint rows seen in nstep steps from keyframe 0 (helps size nconmax/njmax)."""
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    ncon = nefc = 0
    for _ in range(nstep):
        mujoco.mj_step(m, d)
        ncon, nefc = max(ncon, d.ncon), max(nefc, d.nefc)
    return ncon, nefc


def summary(m):
    col = gpulib.collision_geoms(m)
    pairs = gpulib.pair_type_counts(m)
    convex = sum(n for (a, b), n in pairs.items() if gpulib.warp_collider(a, b) != "primitive")
    no_mjx = sum(n for (a, b), n in pairs.items() if not gpulib.mjx_has_collider(a, b))
    col_mesh = [int(m.geom_dataid[g]) for g in col if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    ncon, nefc = max_contacts(m)
    acts = [f"{enum_name(mujoco.mjtGain, m.actuator_gaintype[i])}/{enum_name(mujoco.mjtBias, m.actuator_biastype[i])}"
            for i in range(m.nu)]
    return {
        "timestep [s]": f"{m.opt.timestep:g}",
        "integrator": enum_name(mujoco.mjtIntegrator, m.opt.integrator),
        "cone": enum_name(mujoco.mjtCone, m.opt.cone),
        "solver": enum_name(mujoco.mjtSolver, m.opt.solver),
        "iterations / ls_iterations": f"{m.opt.iterations} / {m.opt.ls_iterations}",
        "eulerdamp": "off" if m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_EULERDAMP else "on",
        "geoms (all)": m.ngeom,
        "collision geoms": len(col),
        "collision geom types": counts(gpulib.type_name(m.geom_type[g]) for g in col),
        "contype/conaffinity": counts(f"{m.geom_contype[g]}/{m.geom_conaffinity[g]}" for g in col),
        "condim (geoms)": counts(int(m.geom_condim[g]) for g in col),
        "explicit pairs / excludes": f"{m.npair} / {m.nexclude}",
        "candidate pairs": sum(pairs.values()),
        "  of which Warp 'convex'": convex,
        "  of which MJX-JAX can't do": no_mjx,
        "collision meshes (max verts)": f"{len(col_mesh)} ({max((m.mesh_vertnum[i] for i in col_mesh), default=0)})",
        "nconmax / njmax in XML": f"{m.nconmax} / {m.njmax}",
        "max ncon / nefc in 1 s": f"{ncon} / {nefc}" if m.nkey else "(no keyframe)",
        "actuators (gain/bias)": counts(acts),
    }


def key_diff(name, limit=24):
    folder, _, _, normal, mjx_file = PAIRS[name]
    a = (MENAGERIE / folder / normal).read_text().splitlines()
    b = (MENAGERIE / folder / mjx_file).read_text().splitlines()
    print(f"\n--- {normal}\n+++ {mjx_file}   (only changed lines about collisions/solver/actuators)")
    shown = 0
    for line in difflib.unified_diff(a, b, lineterm="", n=0):
        if line[:1] in "+-" and not line.startswith(("+++", "---")) and KEYWORDS.search(line):
            print(line if len(line) < 110 else line[:107] + "...")
            shown += 1
            if shown == limit:
                print("... (truncated)")
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--diff", choices=list(PAIRS), help="also show the key XML diff of this robot")
    args = parser.parse_args()
    for name, (folder, scene, scene_mjx, _, _) in PAIRS.items():
        left = summary(mujoco.MjModel.from_xml_path(str(MENAGERIE / folder / scene)))
        right = summary(mujoco.MjModel.from_xml_path(str(MENAGERIE / folder / scene_mjx)))
        print(f"\n{folder}: {scene}  vs  {scene_mjx}")
        for key in left:
            mark = " " if left[key] == right[key] else "*"
            print(f"{mark} {key:29s} {str(left[key]):38s} | {right[key]}")
    if args.diff:
        key_diff(args.diff)
