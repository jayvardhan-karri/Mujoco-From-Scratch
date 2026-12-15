"""Lesson 16.4: colliders of our own models before and after the GPU conversion.

Same colouring as render_collision_geoms.py (lesson 16.2): opaque = takes part in a candidate pair,
coloured by geom type; ghost = visual only. Saves site/img/ch16/collision_quadrotor.png and collision_rover.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402

from render_collision_geoms import COLORS, render  # noqa: E402  (examples/ch16/render_collision_geoms.py)

ROOT = Path(__file__).resolve().parents[2]
PAIRS = {"quadrotor": ("examples/ch11/quadrotor.xml", "examples/ch16/quadrotor_gpu.xml", ([0, 0, 0.98], 0.75, 135, -30)),
         "rover": ("examples/ch16/rover.xml", "examples/ch16/rover_gpu.xml", ([0.45, 0, 0.1], 1.4, 140, -25))}

for name, (before, after, cam) in PAIRS.items():
    qpos = mujoco.MjModel.from_xml_path(str(ROOT / before)).key(0).qpos
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.6), dpi=110)
    for ax, path in zip(axes, (before, after)):
        img, n_col, n_pairs = render(ROOT / path, qpos, cam)
        ax.imshow(img)
        ax.set_title(f"{Path(path).name}\n{n_col} colliding robot geoms, {n_pairs} pairs", fontsize=9)
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    fig.legend(handles, COLORS.keys(), loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    out = ROOT / "site" / "img" / "ch16" / f"collision_{name}.png"
    fig.savefig(out)
    plt.close(fig)
    print("saved", out.relative_to(ROOT))
