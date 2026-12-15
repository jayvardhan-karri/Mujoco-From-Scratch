"""What does the sensor 'noise' attribute actually do? Let's test it."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "imu_rig.xml"))
data = mujoco.MjData(model)

print("model.sensor_noise:", model.sensor_noise)       # the values from the XML are stored...
for trial in range(3):
    mujoco.mj_forward(model, data)                     # same state, computed three times
    print("gyro:", data.sensor("gyro").data, " accel:", data.sensor("accel").data)
