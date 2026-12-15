"""Why a robot's neighbouring links don't collide: parent-child filtering and <exclude>."""
import mujoco

XML = """
<mujoco>
  <option gravity="0 0 0">
    <flag filterparent="{filterparent}"/>
  </option>
  <worldbody>
    <body name="link1">
      <joint type="hinge" axis="0 1 0"/>
      <geom name="g1" type="capsule" fromto="0 0 0 0.3 0 0" size="0.04"/>
      <body name="link2" pos="0.3 0 0">
        <joint type="hinge" axis="0 1 0"/>
        <geom name="g2" type="capsule" fromto="0 0 0 0.3 0 0" size="0.04"/>
        <body name="link3" pos="0.3 0 0">
          <joint type="hinge" axis="0 1 0"/>
          <geom name="g3" type="capsule" fromto="0 0 0 0.3 0 0" size="0.04"/>
        </body>
      </body>
    </body>
  </worldbody>
  {contact}
</mujoco>
"""


def contacts(filterparent, contact=""):
    model = mujoco.MjModel.from_xml_string(XML.format(filterparent=filterparent, contact=contact))
    data = mujoco.MjData(model)
    data.qpos[:] = [0.0, 2.6, 2.6]           # fold the arm so link3 comes back over link1
    mujoco.mj_forward(model, data)
    names = lambda c: "-".join(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in c.geom)
    return sorted(names(data.contact[i]) for i in range(data.ncon))


print("default (filterparent on)    :", contacts("enable"))
print("filterparent disabled        :", contacts("disable"))
print("plus <exclude body1=link1 body2=link3>:",
      contacts("enable", '<contact><exclude body1="link1" body2="link3"/></contact>'))
