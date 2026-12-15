"""A render smoke test for CI and headless Linux: fails (exit code 1) if the image is blank.

On Linux without a display, choose the OpenGL backend BEFORE mujoco is imported:
  MUJOCO_GL=egl     (GPU driver, fast)      MUJOCO_GL=osmesa  (CPU only, slow, works anywhere)
"""
import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")      # respect a value set by the CI job

import mujoco  # noqa: E402  (must come after MUJOCO_GL is set)
import numpy as np  # noqa: E402

import dronescene as ds  # noqa: E402

print(f"platform {sys.platform}, MUJOCO_GL = {os.environ.get('MUJOCO_GL', '(unset)')}, "
      f"mujoco {mujoco.__version__}")
model, data = ds.load_world()
with mujoco.Renderer(model, height=120, width=160) as renderer:
    renderer.update_scene(data, camera="chase")
    img = renderer.render()
contrast = float(img.std())
print(f"rendered {img.shape}, mean {img.mean():.1f}, std {contrast:.1f}")
if contrast < 5.0:                                   # one flat colour = nothing was drawn
    sys.exit("FAIL: the rendered image is blank")
print("OK: rendering works on this machine")
