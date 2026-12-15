"""A classic template bug: pasting a NumPy array straight into an f-string."""
import mujoco
import numpy as np

pos = np.array([0.0, 0.0, 0.5])

XML = f"""
<mujoco>
  <worldbody>
    <body pos="{pos}">
      <freejoint/>
      <geom type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""

print(XML.splitlines()[3])  # look at the line we generated
model = mujoco.MjModel.from_xml_string(XML)
