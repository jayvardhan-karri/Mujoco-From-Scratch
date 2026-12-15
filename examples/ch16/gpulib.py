"""gpulib.py - small helpers shared by the chapter-16 scripts.

  candidate_pairs(m)     geom pairs that MuJoCo will test for contact (the same rules as the C engine:
                         explicit <pair>s, then contype/conaffinity, no self/parent-child, <exclude>)
  pair_type_counts(m)    how many candidate pairs there are of each (type, type) combination
  warp_collider(t1, t2)  which MuJoCo Warp collider handles a type pair: "primitive" or "convex" (GJK/EPA)
  mjx_has_collider(t1, t2)  does the JAX implementation of MJX have a collision function for the pair?

The two lookup tables are read from the installed packages (private modules, so they may move in a
future version): mujoco_warp/_src/collision_driver.py and mujoco/mjx/_src/collision_driver.py.
"""
from collections import Counter

import mujoco
import numpy as np

GEOM = mujoco.mjtGeom


def candidate_pairs(m):
    """List of (geom1, geom2, pair_id) that the collision detector considers (pair_id = -1: from contype)."""
    out, seen = [], set()
    for i in range(m.npair):                                  # 1) explicit <contact><pair>
        g1, g2 = sorted((int(m.pair_geom1[i]), int(m.pair_geom2[i])))
        seen.add((g1, g2))
        out.append((g1, g2, i))
    excluded = set(int(s) for s in m.exclude_signature)        # 2) <exclude body1 body2>
    filterparent = not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    weld, parent = m.body_weldid, m.body_parentid
    for g1 in range(m.ngeom):                                  # 3) every pair allowed by contype/conaffinity
        for g2 in range(g1 + 1, m.ngeom):
            if not (m.geom_contype[g1] & m.geom_conaffinity[g2] or m.geom_contype[g2] & m.geom_conaffinity[g1]):
                continue
            b1, b2 = sorted((int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])))
            w1, w2 = weld[b1], weld[b2]
            if w1 == w2:                                       # same (welded) body: never collide
                continue
            if filterparent and w1 != 0 and w2 != 0 and (w1 == weld[parent[w2]] or w2 == weld[parent[w1]]):
                continue                                       # parent-child bodies: filtered by default
            if (b1 << 16) + b2 in excluded:
                continue
            t1, t2 = m.geom_type[g1], m.geom_type[g2]
            if t1 == GEOM.mjGEOM_PLANE and t2 in (GEOM.mjGEOM_PLANE, GEOM.mjGEOM_HFIELD):
                continue
            if t2 == GEOM.mjGEOM_PLANE and t1 == GEOM.mjGEOM_HFIELD:
                continue
            if (g1, g2) not in seen:
                seen.add((g1, g2))
                out.append((g1, g2, -1))
    return out


def type_name(t):
    return GEOM(int(t)).name.removeprefix("mjGEOM_").lower()


def pair_key(m, g1, g2):
    """('plane', 'sphere')-style key, smaller type id first (the order the collision tables use)."""
    t1, t2 = sorted((int(m.geom_type[g1]), int(m.geom_type[g2])))
    return type_name(t1), type_name(t2)


def pair_type_counts(m):
    return Counter(pair_key(m, g1, g2) for g1, g2, _ in candidate_pairs(m))


def collision_geoms(m):
    """Geoms that can collide with anything (contype or conaffinity non-zero)."""
    return np.flatnonzero((m.geom_contype != 0) | (m.geom_conaffinity != 0))


def _type_id(name):
    return int(getattr(GEOM, "mjGEOM_" + name.upper()))


def warp_collider(name1, name2):
    from mujoco_warp._src.collision_driver import MJ_COLLISION_TABLE
    t1, t2 = sorted((_type_id(name1), _type_id(name2)))
    for (a, b), kind in MJ_COLLISION_TABLE.items():
        if (int(a), int(b)) == (t1, t2):
            return kind.name.lower()
    if GEOM.mjGEOM_SDF in (t1, t2):
        return "sdf"
    return "none"


def mjx_has_collider(name1, name2):
    from mujoco.mjx._src.collision_driver import has_collision_fn
    from mujoco.mjx._src.types import GeomType
    t1, t2 = sorted((_type_id(name1), _type_id(name2)))
    try:
        return has_collision_fn(GeomType(t1), GeomType(t2))
    except ValueError:                                         # e.g. SDF is not even a GeomType in MJX
        return False
