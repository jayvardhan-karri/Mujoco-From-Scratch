"""nbrender.py - notebook-style rendering helpers for lesson 17.3 (no window needed).

    from nbrender import Shots, label
    with Shots(model, height=240, width=320) as shots:
        img = shots.rgb(data, camera="fpv")
        tile = shots.grid(data, ["fpv", "down", "chase", "side"], cols=2)
"""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def label(img, text):
    """Return a copy of an RGB image with a small dark caption box in the top-left corner."""
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    font = ImageFont.load_default(size=max(12, img.shape[0] // 16))
    box = draw.textbbox((8, 6), text, font=font)
    draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(20, 20, 20))
    draw.text((8, 6), text, fill=(255, 255, 255), font=font)
    return np.asarray(pil)


class Shots:
    """One mujoco.Renderer, reused for every picture: colour, depth, segmentation, grids."""

    def __init__(self, model, height=240, width=320):
        self.model = model
        self.renderer = mujoco.Renderer(model, height=height, width=width)

    def rgb(self, data, camera=-1, option=None):
        """Colour image (H, W, 3) uint8 from a camera name/id or an MjvCamera."""
        self.renderer.update_scene(data, camera=camera, scene_option=option)
        return self.renderer.render()

    def depth(self, data, camera=-1, option=None):
        """Depth image (H, W) float32, metres along the camera's view axis."""
        self.renderer.enable_depth_rendering()
        try:
            return self.rgb(data, camera, option)
        finally:
            self.renderer.disable_depth_rendering()   # back to colour, even after an error

    def segmentation(self, data, camera=-1, option=None):
        """(H, W, 2) int32: [:, :, 0] = object id, [:, :, 1] = object type (-1 = background)."""
        self.renderer.enable_segmentation_rendering()
        try:
            return self.rgb(data, camera, option)
        finally:
            self.renderer.disable_segmentation_rendering()

    def grid(self, data, cameras, cols=2, option=None):
        """Several cameras side by side in ONE image, each tile labelled with its camera name."""
        tiles = [label(self.rgb(data, cam, option), str(cam)) for cam in cameras]
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)          # pad the last row
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        return np.vstack(rows)

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
