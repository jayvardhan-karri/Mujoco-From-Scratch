"""How deep does a resting box sink into the floor? Effect of mass, solref and solimp."""
import mujoco

XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1" solref="{solref}" solimp="{solimp}"/>
    <body name="box" pos="0 0 0.1">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="{mass}" solref="{solref}" solimp="{solimp}"/>
    </body>
  </worldbody>
</mujoco>
"""


def resting_penetration(mass=1.0, solref="0.02 1", solimp="0.9 0.95 0.001"):
    model = mujoco.MjModel.from_xml_string(XML.format(mass=mass, solref=solref, solimp=solimp))
    data = mujoco.MjData(model)
    for _ in range(1000):                                   # 2 s to settle
        mujoco.mj_step(model, data)
    return (0.1 - data.qpos[2]) * 1000                      # mm below the touching height


print("mass   0.1 kg: %.3f mm" % resting_penetration(mass=0.1))
print("mass   1   kg: %.3f mm" % resting_penetration(mass=1.0))
print("mass 100   kg: %.3f mm" % resting_penetration(mass=100.0))
print()
for solref in ["0.04 1", "0.02 1", "0.01 1", "0.004 1"]:
    print(f"solref {solref:8s}: {resting_penetration(solref=solref):.3f} mm")
print()
for solimp in ["0.9 0.95 0.001", "0.95 0.99 0.001", "0.99 0.999 0.001", "0.5 0.95 0.01"]:
    print(f"solimp {solimp:16s}: {resting_penetration(solimp=solimp):.3f} mm")
