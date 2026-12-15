"""Load a mesh that exists only in memory, using a virtual file system (MjVfs)."""
import mujoco

# A square pyramid as OBJ text, generated in Python (it never touches the disk)
obj_text = """v -0.1 -0.1 0
v 0.1 -0.1 0
v 0.1 0.1 0
v -0.1 0.1 0
v 0 0 0.15
f 1 4 3 2
f 1 2 5
f 2 3 5
f 3 4 5
f 4 1 5
"""

XML = """
<mujoco>
  <asset><mesh name="pyramid" file="pyramid.obj"/></asset>
  <worldbody>
    <body name="pyramid" pos="0 0 1"><freejoint/><geom type="mesh" mesh="pyramid"/></body>
  </worldbody>
</mujoco>
"""

with mujoco.MjVfs() as vfs:                     # a dict-like store of "files"
    vfs["pyramid.obj"] = obj_text.encode()      # values must be bytes
    print("in vfs:", "pyramid.obj" in vfs)
    model = mujoco.MjModel.from_xml_string(XML, vfs=vfs)

    spec = mujoco.MjSpec.from_string(XML, vfs=vfs)   # the same works for specs ...
    spec.body("pyramid").pos = [0, 0, 2]
    model2 = spec.compile(vfs=vfs)                    # ... and when compiling them

print("vertices:", model.mesh_vertnum[0], " mass:", round(model.body("pyramid").mass[0], 3), "kg")
print("spec version starts at z =", model2.body("pyramid").pos[2])
