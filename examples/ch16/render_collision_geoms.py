"""Lesson 16.2: render what actually collides in a Menagerie robot and in its _mjx variant.

Every geom that takes part in at least one candidate collision pair is drawn opaque and coloured by
its type; every other robot geom (visual meshes, disabled colliders) is drawn as a faint ghost.
Saves site/img/ch16/collision_<robot>.png (normal model left, _mjx variant right).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import gpulib  # noqa: E402  (examples/ch16/gpulib.py)

ROOT = Path(__file__).resolve().parents[2]
MENAGERIE = ROOT / "third_party" / "mujoco_menagerie"
OUT = ROOT / "site" / "img" / "ch16"
COLORS = {"sphere": (0.90, 0.20, 0.20), "capsule": (0.95, 0.60, 0.10), "box": (0.20, 0.45, 0.90),
          "cylinder": (0.60, 0.30, 0.80), "mesh": (0.20, 0.70, 0.30), "ellipsoid": (0.9, 0.9, 0.2)}
#        robot    folder, normal scene, mjx scene, keyframe, camera (lookat, distance, azimuth, elevation)
ROBOTS = {"go2":   ("unitree_go2", "scene.xml", "scene_mjx.xml", "home", ([0, 0, 0.18], 1.0, 135, -20)),
          "g1":    ("unitree_g1", "scene.xml", "scene_mjx.xml", "stand", ([0, 0, 0.6], 2.3, 150, -10)),
          "panda": ("franka_emika_panda", "scene.xml", "mjx_scene.xml", "home", ([0.3, 0, 0.4], 1.4, 140, -20))}


def render(path, qpos, cam_args, size=380):
    m = mujoco.MjModel.from_xml_path(str(path))
    colliding = {g for pair in gpulib.candidate_pairs(m) for g in pair[:2]}
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0:                     # world geoms (floor): leave as they are
            continue
        m.geom_matid[g] = -1                          # so that geom_rgba is used
        m.geom_group[g] = 0                           # make every geom visible
        name = gpulib.type_name(m.geom_type[g])
        m.geom_rgba[g] = (*COLORS[name], 1.0) if g in colliding else (0.6, 0.6, 0.6, 0.12)
    d = mujoco.MjData(m)
    d.qpos[:] = qpos                                  # same pose for both variants
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = cam_args
    with mujoco.Renderer(m, size, size) as r:
        r.update_scene(d, cam)
        img = r.render()
    n_col = len([g for g in colliding if m.geom_bodyid[g] != 0])
    return img, n_col, len(gpulib.candidate_pairs(m))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for robot, (folder, normal, mjx_scene, key, cam_args) in ROBOTS.items():
        fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.6), dpi=110)
        ref = mujoco.MjModel.from_xml_path(str(MENAGERIE / folder / normal))
        qpos = ref.key(key).qpos                          # pose from the normal model's keyframe
        for ax, fname in zip(axes, (normal, mjx_scene)):
            img, n_col, n_pairs = render(MENAGERIE / folder / fname, qpos, cam_args)
            ax.imshow(img)
            ax.set_title(f"{fname}\n{n_col} colliding robot geoms, {n_pairs} pairs", fontsize=9)
            ax.axis("off")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
        fig.legend(handles, COLORS.keys(), loc="lower center", ncol=6, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 0.97))
        fig.savefig(OUT / f"collision_{robot}.png")
        plt.close(fig)
        print("saved", (OUT / f"collision_{robot}.png").relative_to(ROOT))
