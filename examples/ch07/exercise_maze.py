"""Chapter 7 exercise solution: a random maze (depth-first search) built with MjSpec."""
import mujoco
import numpy as np
from snapshot import snapshot, IMG_DIR


def carve_maze(w, h, rng):
    """Randomized depth-first search. Returns the set of open passages between neighbour cells."""
    visited = np.zeros((w, h), dtype=bool)
    stack, passages = [(0, 0)], set()
    visited[0, 0] = True
    while stack:
        x, y = stack[-1]
        options = [(x + dx, y + dy) for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]
                   if 0 <= x + dx < w and 0 <= y + dy < h and not visited[x + dx, y + dy]]
        if not options:
            stack.pop()                                  # dead end: walk back
            continue
        nxt = options[rng.integers(len(options))]
        passages.add(frozenset([(x, y), nxt]))
        visited[nxt] = True
        stack.append(nxt)
    return passages


def add_maze(body, w=8, h=8, cell=0.6, wall_h=0.3, thick=0.04, seed=0):
    passages = carve_maze(w, h, np.random.default_rng(seed))
    n = 0
    for x in range(-1, w):                               # walls between (x, y) and (x+1, y)
        for y in range(h):
            is_door = (x, y) in [(-1, 0), (w - 1, h - 1)]  # entrance and exit
            if not is_door and frozenset([(x, y), (x + 1, y)]) not in passages:
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[(x + 1) * cell, (y + 0.5) * cell, wall_h / 2],
                              size=[thick, cell / 2 + thick, wall_h / 2], rgba=[0.3, 0.4, 0.7, 1])
                n += 1
    for y in range(-1, h):                               # walls between (x, y) and (x, y+1)
        for x in range(w):
            if frozenset([(x, y), (x, y + 1)]) not in passages:
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[(x + 0.5) * cell, (y + 1) * cell, wall_h / 2],
                              size=[cell / 2 + thick, thick, wall_h / 2], rgba=[0.3, 0.4, 0.7, 1])
                n += 1
    return n


spec = mujoco.MjSpec()
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1], pos=[2.4, 2.4, 0])
spec.worldbody.add_light(pos=[2.4, 2.4, 6], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
print("walls:", add_maze(spec.worldbody, seed=1))
ball = spec.worldbody.add_body(name="ball", pos=[0.3, 0.3, 0.1])
ball.add_freejoint()
ball.add_geom(size=[0.1, 0, 0], rgba=[0.9, 0.2, 0.1, 1])

model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
snapshot(model, data, IMG_DIR / "ch07" / "exercise_maze.png", lookat=[2.4, 2.4, 0], distance=7.0,
         azimuth=90, elevation=-90, width=480, height=480, orthographic=True)
