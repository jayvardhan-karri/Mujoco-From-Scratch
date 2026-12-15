"""Paint a 128 x 128 grayscale PNG to use as a heightfield: hills, a crater and a ridge."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

size = 128
v, u = np.mgrid[0:size, 0:size] / (size - 1)      # u: left->right, v: top->bottom, both 0..1

rng = np.random.default_rng(seed=1)
height = gaussian_filter(rng.random((size, size)), sigma=6)    # smooth random hills
height = (height - height.min()) / (height.max() - height.min())
r = np.hypot(u - 0.7, v - 0.3)                                  # crater near the top-right
height += 0.8 * np.exp(-((r - 0.12) / 0.04) ** 2) - 0.6 * np.exp(-(r / 0.08) ** 2)
height += 0.6 * np.exp(-((u - 0.25) / 0.03) ** 2) * (v > 0.4)  # a ridge on the left, lower half

height = (height - height.min()) / (height.max() - height.min())   # 0..1
pixels = (height * 255).astype(np.uint8)                        # 8-bit grayscale: 0 black .. 255 white
path = Path(__file__).parent / "assets" / "terrain.png"
Image.fromarray(pixels, mode="L").save(path)
print("saved", path.name, pixels.shape, pixels.dtype, "min", pixels.min(), "max", pixels.max())
