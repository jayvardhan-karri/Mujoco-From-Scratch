"""What happens with range but no limits? (lesson 2.6)"""
import mujoco

XML = """
<mujoco>
  <compiler autolimits="false"/>
  <worldbody>
    <body>
      <joint type="hinge" range="-90 90"/>
      <geom size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
try:
    mujoco.MjModel.from_xml_string(XML)
except ValueError as err:
    print(err)
