"""Why you reuse one Renderer: time 30 frames made with a new Renderer each vs one shared Renderer."""
import time

import mujoco

import dronescene as ds

N = 30
model, data = ds.load_world()

t0 = time.perf_counter()
for _ in range(N):                                   # the slow way: a new OpenGL context per frame
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        renderer.update_scene(data, camera="chase")
        renderer.render()
new_each = (time.perf_counter() - t0) / N

for height, width in [(240, 320), (720, 1280)]:
    with mujoco.Renderer(model, height=height, width=width) as renderer:   # created once
        renderer.update_scene(data, camera="chase")
        renderer.render()                            # warm-up (first frame uploads textures)
        t0 = time.perf_counter()
        for _ in range(N):
            renderer.update_scene(data, camera="chase")
            renderer.render()
        reused = (time.perf_counter() - t0) / N
    print(f"reused Renderer {width:4d}x{height:<3d}: {1000 * reused:6.2f} ms per frame")
print(f"new Renderer each frame 320x240: {1000 * new_each:6.2f} ms per frame")
