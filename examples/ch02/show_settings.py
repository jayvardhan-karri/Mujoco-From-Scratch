"""Read back the global settings of global_settings.xml (lesson 2.10)."""
from pathlib import Path

import mujoco

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "global_settings.xml"))

print("timestep:   ", model.opt.timestep, "s")
print("gravity:    ", model.opt.gravity)
print("integrator: ", mujoco.mjtIntegrator(model.opt.integrator).name)
print("energy flag:", bool(model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_ENERGY))
print("arena size: ", model.narena / 2**20, "MiB")
print("offscreen:  ", model.vis.global_.offwidth, "x", model.vis.global_.offheight)
print("statistic:  ", "center", model.stat.center, "extent", model.stat.extent)
