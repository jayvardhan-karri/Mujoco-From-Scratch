"""Load quadrotor.xml and print the numbers a flight controller needs."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "quadrotor.xml"))
quad = model.body("quad")

mass = model.body_subtreemass[quad.id]   # body + all its children
g = -model.opt.gravity[2]
print(f"total mass      : {mass:.3f} kg")
print(f"centre of mass  : {quad.ipos.round(4)} m (in body frame)")
print(f"principal inertia: {quad.inertia.round(5)} kg m^2")
print(f"weight          : {mass * g:.3f} N")
print(f"hover thrust    : {mass * g / model.nu:.4f} N per rotor")

print("\nactuators:")
for i in range(model.nu):
    act = model.actuator(i)
    site = model.site(model.actuator_trnid[i, 0]).name
    print(f"  {act.name}: site={site:6s} gear={act.gear.round(3)} "
          f"ctrlrange={act.ctrlrange} tau={act.dynprm[0]}")

print("\nsensors:")
for i in range(model.nsensor):
    s = model.sensor(i)
    print(f"  {s.name:7s} dim={s.dim[0]}  starts at sensordata[{s.adr[0]}]")

max_total = model.actuator_ctrlrange[:, 1].sum()
print(f"\nthrust-to-weight ratio: {max_total / (mass * g):.2f}")
