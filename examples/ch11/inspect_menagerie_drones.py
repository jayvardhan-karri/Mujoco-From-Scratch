"""What is inside the two Menagerie drones? (Always inspect before you control.)"""
from pathlib import Path

import mujoco

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"

for path in [MENAGERIE / "skydio_x2" / "scene.xml", MENAGERIE / "bitcraze_crazyflie_2" / "scene.xml"]:
    model = mujoco.MjModel.from_xml_path(str(path))
    root = model.body(1)                                 # body 0 is the world
    mass = model.body_subtreemass[root.id]
    print(f"=== {path.parent.name}: root body '{root.name}', mass {mass:.4f} kg")
    print(f"timestep {model.opt.timestep} s, integrator "
          f"{mujoco.mjtIntegrator(model.opt.integrator).name}, "
          f"density {model.opt.density}, viscosity {model.opt.viscosity}")
    print(f"centre of mass {root.ipos.round(4)}, principal inertia {root.inertia.round(7)}")
    for i in range(model.nu):
        a = model.actuator(i)
        site = model.site(model.actuator_trnid[i, 0])
        print(f"  actuator {a.name:11s} site={site.name:9s} at {site.pos.round(3)}  "
              f"gear={a.gear.round(5)}  ctrlrange={a.ctrlrange}")
    print("  sensors:", [model.sensor(i).name for i in range(model.nsensor)])
    print("  cameras:", [model.camera(i).name for i in range(model.ncam)])
    for k in range(model.nkey):
        key = model.key(k)
        print(f"  keyframe '{key.name}': z={key.qpos[2]}, ctrl={key.ctrl}")
    print(f"  weight m*g = {mass * 9.81:.5f} N\n")
