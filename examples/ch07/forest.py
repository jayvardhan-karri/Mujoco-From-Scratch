"""A random 'forest' of tree trunks for drone flying, with a seeded RNG and minimum spacing."""
import mujoco
import numpy as np


def sample_positions(n, half_size, min_dist, clear_radius, rng, max_tries=10_000):
    """Rejection sampling: draw random points, keep those far enough from everything else."""
    points = []
    tries = 0
    while len(points) < n and tries < max_tries:
        tries += 1
        p = rng.uniform(-half_size, half_size, size=2)
        if np.linalg.norm(p) < clear_radius:          # keep the take-off area free
            continue
        if any(np.linalg.norm(p - q) < min_dist for q in points):
            continue
        points.append(p)
    return np.array(points), tries


def make_forest(spec, n_trees=60, half_size=5.0, min_dist=0.9, clear_radius=1.5, seed=0):
    """Add tree trunks (cylinders) with leafy tops to spec.worldbody. Returns the xy positions."""
    rng = np.random.default_rng(seed)
    xy, tries = sample_positions(n_trees, half_size, min_dist, clear_radius, rng)
    for k, (x, y) in enumerate(xy):
        radius = rng.uniform(0.08, 0.15)
        height = rng.uniform(2.0, 4.0)
        spec.worldbody.add_geom(name=f"tree_{k}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                pos=[x, y, height / 2], size=[radius, height / 2, 0],
                                rgba=[0.45, 0.3, 0.15, 1])
        spec.worldbody.add_geom(name=f"leaves_{k}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                                pos=[x, y, height], size=[0.5, 0.5, 0.7],
                                rgba=[0.2, 0.55 + 0.2 * rng.random(), 0.2, 1])
    print(f"placed {len(xy)} of {n_trees} trees after {tries} tries")
    return xy
