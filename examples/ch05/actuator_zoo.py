"""Every actuator shortcut compiles to the same general actuator. Print what each became."""
import mujoco

XML = """
<mujoco>
  <worldbody>
    <body>
      <joint name="j" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.03" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor       name="motor"       joint="j"/>
    <position    name="position"    joint="j" kp="20" kv="2"/>
    <velocity    name="velocity"    joint="j" kv="3"/>
    <intvelocity name="intvelocity" joint="j" kp="20" actrange="-1.5 1.5"/>
    <damper      name="damper"      joint="j" kv="4" ctrlrange="0 1"/>
    <general     name="general"     joint="j" gainprm="20" biasprm="0 -20 -2"
                 biastype="affine"/>
  </actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)

print(f"{'name':12s} {'dyn':11s} {'gain':7s} {'bias':7s} gainprm[:3]      biasprm[:3]")
for i in range(model.nu):
    a = model.actuator(i)
    dyn = mujoco.mjtDyn(a.dyntype[0]).name[6:]       # strip the 'mjDYN_' prefix
    gain = mujoco.mjtGain(a.gaintype[0]).name[7:]
    bias = mujoco.mjtBias(a.biastype[0]).name[7:]
    print(f"{a.name:12s} {dyn:11s} {gain:7s} {bias:7s} "
          f"{str(a.gainprm[:3]):16s} {a.biasprm[:3]}")
