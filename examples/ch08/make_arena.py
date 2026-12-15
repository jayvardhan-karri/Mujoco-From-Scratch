"""make_arena(): load the reusable arena and attach any robot spec to it (lesson 8.6)."""
from pathlib import Path

import mujoco
import numpy as np

ARENA_XML = Path(__file__).parent / "arena" / "arena.xml"


def add_random_boxes(arena, n, seed, keep_out, min_dist=0.7):
    """Add n static boxes at random free spots. keep_out: list of (x, y, radius) circles to avoid."""
    rng = np.random.default_rng(seed)
    # avoid the arena's own obstacles too: look them up in the spec by name
    for geom in arena.geoms:
        if geom.name.startswith(("crate", "pillar")):
            keep_out.append((geom.pos[0], geom.pos[1], 0.6))
    placed = []
    for _ in range(2000):                       # rejection sampling, as in lesson 7.5
        if len(placed) == n:
            break
        x, y = rng.uniform(-2.6, 2.6), rng.uniform(-2.6, 0.9)   # stay off the ramp strip (y > 1)
        if any(np.hypot(x - kx, y - ky) < r for kx, ky, r in keep_out):
            continue
        if any(np.hypot(x - px, y - py) < min_dist for px, py in placed):
            continue
        placed.append((x, y))
        size = rng.uniform(0.08, 0.2)
        arena.worldbody.add_geom(name=f"random_box{len(placed)}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                 pos=[x, y, size], size=[size, size, size],
                                 euler=[0, 0, rng.uniform(0, 90)], material="obstacle")
    return placed


def make_arena(robot=None, prefix="robot/", pos=(0.0, 0.0, 0.0), yaw=0.0,
               n_random_boxes=0, seed=None):
    """Return an MjSpec of the arena, with `robot` (an MjSpec) attached at pos/yaw (degrees)."""
    arena = mujoco.MjSpec.from_file(str(ARENA_XML))
    if n_random_boxes:
        goal = arena.site("goal").pos
        keep_out = [(pos[0], pos[1], 0.8), (goal[0], goal[1], 0.6)]
        add_random_boxes(arena, n_random_boxes, seed, keep_out)
    if robot is not None:
        frame = arena.worldbody.add_frame(pos=list(pos), euler=[0, 0, yaw])
        arena.attach(robot, prefix=prefix, frame=frame)
    return arena
