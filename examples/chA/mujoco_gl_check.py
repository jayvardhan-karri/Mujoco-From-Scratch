"""Which OpenGL backend does mujoco.Renderer use? Try MUJOCO_GL values in child processes.

On Linux servers without a display you set MUJOCO_GL=egl (GPU) or osmesa (CPU).
Here we show what each value does on the current OS (the child process prints the result).
"""
import os
import platform
import subprocess
import sys

CHILD = """
import mujoco
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>")
with mujoco.Renderer(m, 48, 64) as r:
    r.update_scene(mujoco.MjData(m))
    print("rendered", r.render().shape)
"""

print("OS:", platform.system())
for value in ["", "glfw", "egl"]:
    env = dict(os.environ, MUJOCO_GL=value)
    p = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True)
    lines = (p.stdout + p.stderr).strip().splitlines()
    print(f"MUJOCO_GL={value!r:8s} -> {lines[-1] if lines else '(no output)'}")
