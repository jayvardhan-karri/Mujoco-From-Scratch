"""Chapter 8 exercise solution: a hexagonal prism mesh generated as OBJ text, loaded through MjVfs."""
import mujoco
import numpy as np


def hex_prism_obj(a, h):
    """OBJ text for a regular hexagonal prism: side length a, height h, base on z = 0."""
    lines = []
    for z in (0.0, h):                                   # vertices 1-6 bottom, 7-12 top
        for k in range(6):
            angle = np.radians(60 * k)
            lines.append(f"v {a * np.cos(angle):.6f} {a * np.sin(angle):.6f} {z}")
    lines.append("f 6 5 4 3 2 1")                        # bottom, seen from below: counter-clockwise
    lines.append("f 7 8 9 10 11 12")                     # top, seen from above
    for k in range(6):                                   # six rectangular sides
        n = (k + 1) % 6
        lines.append(f"f {k + 1} {n + 1} {n + 7} {k + 7}")
    return "\n".join(lines) + "\n"


a, h = 0.05, 0.03
XML = """
<mujoco>
  <asset><mesh name="hex" file="hex.obj" inertia="exact"/></asset>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body name="nut" pos="0 0 0.5"><freejoint/><geom type="mesh" mesh="hex"/></body>
  </worldbody>
</mujoco>
"""
with mujoco.MjVfs() as vfs:
    vfs["hex.obj"] = hex_prism_obj(a, h).encode()
    model = mujoco.MjModel.from_xml_string(XML, vfs=vfs)

expected = 1000 * (3 * np.sqrt(3) / 2 * a**2) * h        # density x hexagon area x height
print(f"mass from MuJoCo: {model.body('nut').mass[0]:.4f} kg, by hand: {expected:.4f} kg")
data = mujoco.MjData(model)
while data.time < 1.0:
    mujoco.mj_step(model, data)
print(f"at rest: body frame z = {data.body('nut').xpos[2]:.4f} m (the file's origin, the bottom face),"
      f" centre of mass z = {data.body('nut').xipos[2]:.4f} m (h/2 = {h / 2})")
