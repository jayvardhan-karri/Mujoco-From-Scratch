import mujoco

XML = """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 1">
      <freejoint name="root"/>
      <geom type="box" size="0.2 0.2 0.05"/>
      <body name="arm" pos="0 0 -0.1">
        <joint name="wrist" type="ball"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.02"/>
        <body name="finger" pos="0 0 -0.3">
          <joint name="knuckle" type="hinge" axis="1 0 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.1" size="0.01"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
print(model.nq, model.nv, model.njnt, model.nbody)
print(model.joint("knuckle").qposadr, model.joint("knuckle").dofadr)
