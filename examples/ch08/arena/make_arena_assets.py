"""Create the arena's asset files: a floor tile texture (PNG) and a ramp mesh (OBJ)."""
from pathlib import Path

import numpy as np
from PIL import Image

ASSETS = Path(__file__).parent / "assets"
ASSETS.mkdir(exist_ok=True)

# Floor tile: 256 x 256 pixels = 1 m x 1 m (the material repeats it once per metre),
# light concrete-like noise with a dark border, so the floor shows a 1 m grid.
rng = np.random.default_rng(0)
tile = 180 + 12 * rng.standard_normal((256, 256))
tile[:4, :] = tile[-4:, :] = tile[:, :4] = tile[:, -4:] = 90        # grid lines
tile[126:130, :] = tile[:, 126:130] = 140                            # fainter 0.5 m lines
rgb = np.stack([tile, tile * 1.02, tile * 1.06], axis=-1)            # a slightly cool grey
Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(ASSETS / "floor.png")

# Ramp: a wedge 1 m long (x), 1 m wide (y), 0.25 m high, rising towards +x
ramp = """v 0 -0.5 0
v 1 -0.5 0
v 1 -0.5 0.25
v 0  0.5 0
v 1  0.5 0
v 1  0.5 0.25
f 1 2 3
f 4 6 5
f 1 4 5 2
f 2 5 6 3
f 1 3 6 4
"""
(ASSETS / "ramp.obj").write_text(ramp)
print("wrote", sorted(p.name for p in ASSETS.iterdir()))
