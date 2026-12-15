"""Loading XML + assets from memory: the 4.x way (MjVfs) instead of the old assets dict."""
import mujoco

XML = """
<mujoco>
  <asset><mesh name="tetra" file="tetra.obj"/></asset>
  <worldbody><body><freejoint/><geom type="mesh" mesh="tetra"/></body></worldbody>
</mujoco>
"""
OBJ = b"v 0 0 0\nv .1 0 0\nv 0 .1 0\nv 0 0 .1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"

# Old (3.x tutorials):  mujoco.MjModel.from_xml_string(XML, {"tetra.obj": OBJ})   # deprecated since 3.8.1
with mujoco.MjVfs() as vfs:             # a 'virtual file system' that lives in memory
    vfs["tetra.obj"] = OBJ
    model = mujoco.MjModel.from_xml_string(XML, vfs=vfs)
print("loaded from memory: nmesh =", model.nmesh, " mesh vertices =", model.mesh_vertnum[0])
