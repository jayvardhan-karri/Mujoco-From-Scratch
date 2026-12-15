"""Every sensor's slice of data.sensordata, and what it reads."""
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "sensor_tour.xml"))
data = mujoco.MjData(model)
np.set_printoptions(precision=3, suppress=True)

data.ctrl[0] = 2.0                       # push the pendulum with 2 N m
for _ in range(250):                     # 0.5 s
    mujoco.mj_step(model, data)

print("nsensor =", model.nsensor, " nsensordata =", model.nsensordata)
print(f"{'name':11s} {'type':14s} adr dim  value")
for i in range(model.nsensor):
    s = model.sensor(i)
    kind = mujoco.mjtSensor(s.type[0]).name[7:].lower()     # 'mjSENS_TOUCH' -> 'touch'
    adr, dim = s.adr[0], s.dim[0]
    print(f"{s.name:11s} {kind:14s} {adr:3d} {dim:3d}  {data.sensordata[adr:adr + dim]}")
