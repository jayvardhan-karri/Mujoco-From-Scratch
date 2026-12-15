"""Render the fog corridor offscreen with Studio's Filament renderer: no fog vs filament.fog.

Colour, depth and segmentation for each, from the drone's FPV camera. Writes
site/img/ch17/filament_fog_modes.png and prints which images fog changed.
Uses the renderer pieces that MuJoCo Studio's NativeViewer uses (mujoco 4.1.0); these are
lower-level, less documented APIs that may change in later versions.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "site" / "img" / "ch17"
W, H = 480, 270


def render_one(fog, npz):
    """Child process: one Filament context per process (simplest clean teardown)."""
    import mujoco
    from mujoco import mjrf
    from mujoco.rendering.filament import renderer
    from mujoco.studio import native_viewer_cc, ux, window

    spec = mujoco.MjSpec.from_file(str(HERE / "fog_corridor.xml"))
    if fog:
        for name, value in [("enabled", [1]), ("color", [0.72, 0.76, 0.8]), ("distance", [1.0]),
                            ("density", [0.25]), ("height_falloff", [0.0])]:
            spec.add_numeric(name=f"filament.fog.{name}", data=value)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:3] = [0, 0, 1.5]
    mujoco.mj_forward(model, data)

    win = window.Window("offscreen", W, H, "opengl_headless")   # noqa: F841 (keeps GL alive)
    ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
    rend = renderer.Renderer(ctx)
    scene = native_viewer_cc.ModelScene(rend.context, rend.scene("scn"), model)
    cam = mujoco.MjvCamera()
    cam.type, cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, model.camera("fpv").id
    out = {}
    for mode, draw in [("rgb", mjrf.DrawMode.DRAW_MODE_DEFAULT), ("depth", mjrf.DrawMode.DRAW_MODE_DEPTH),
                       ("seg", mjrf.DrawMode.DRAW_MODE_SEGMENTATION_BY_COLOR)]:
        pixels = np.zeros((H, W, 3), np.uint8)
        rend.target("out", pixels)
        scene.sync(W, H, model, data, mujoco.MjvPerturb(), cam, mujoco.MjvOption(), [])
        view = renderer.View(scene="scn", target="out", camera=ux.view_camera(model, data, cam, W / H),
                             draw_mode=draw, headlight=True,
                             headlight_color=tuple(model.vis.headlight.diffuse),
                             headlight_intensity=scene.get_headlight_intensity())
        for _ in range(3):                          # let Filament's frame pipeline settle
            rend.render([view])
        out[mode] = pixels.copy()
    np.savez(npz, **out)
    sys.stdout.flush()
    os._exit(0)                                     # skip Filament teardown on exit


if __name__ == "__main__":
    if len(sys.argv) == 3:                          # child: python filament_fog_check.py <fog> <file>
        render_one(sys.argv[1] == "1", sys.argv[2])
    results = {}
    for fog in (0, 1):
        npz = OUT / f"_filament_{fog}.npz"
        subprocess.run([sys.executable, __file__, str(fog), str(npz)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        results[fog] = dict(np.load(npz))
        npz.unlink()
    for mode in ("rgb", "depth", "seg"):
        diff = np.abs(results[0][mode].astype(int) - results[1][mode]).mean()
        print(f"{mode:5s}: mean |fog - no fog| = {diff:5.1f}  ->  {'CHANGED' if diff else 'identical'}")
    import mediapy
    rows = [np.hstack([results[f][m] for m in ("rgb", "depth", "seg")]) for f in (0, 1)]
    mediapy.write_image(OUT / "filament_fog_modes.png", np.vstack(rows))
