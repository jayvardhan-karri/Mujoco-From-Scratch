"""cutoff: clip a sensor's output, like a real accelerometer's measurement range."""
import mujoco
import numpy as np

XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body name="box" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" mass="0.5"/>
      <site name="imu"/>
    </body>
  </worldbody>
  <sensor>
    <accelerometer name="acc_raw"     site="imu"/>
    <accelerometer name="acc_4g"      site="imu" cutoff="39.24"/>
  </sensor>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

peak_raw, peak_4g = 0.0, 0.0
for _ in range(500):                                    # drop and land
    mujoco.mj_step(model, data)
    peak_raw = max(peak_raw, np.abs(data.sensor("acc_raw").data).max())
    peak_4g = max(peak_4g, np.abs(data.sensor("acc_4g").data).max())

print(f"largest |component| without cutoff: {peak_raw:8.1f} m/s^2")
print(f"largest |component| with cutoff    : {peak_4g:8.1f} m/s^2")
