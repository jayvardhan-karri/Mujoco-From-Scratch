"""Which corner is which? A 3 x 3 heightfield written with the XML elevation attribute."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <asset>
    <hfield name="tiny" nrow="3" ncol="3" size="1 1 1 0.1"
            elevation="1 0 0
                       0 0 0
                       0 0 0.5"/>
  </asset>
  <worldbody><geom type="hfield" hfield="tiny"/></worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print("hfield_data as stored:\n", model.hfield_data.reshape(3, 3))
geom_id = np.zeros(1, dtype=np.int32)
for x, y in [(-1, 1), (1, 1), (-1, -1), (1, -1)]:
    start = np.array([0.99 * x, 0.99 * y, 5.0])
    height = 5.0 - mujoco.mj_ray(model, data, start, np.array([0, 0, -1.0]), None, 1, -1, geom_id)
    print(f"corner x={x:+d} y={y:+d}: height {height:.2f}")
