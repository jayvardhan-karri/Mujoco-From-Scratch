"""Which settings make a falling 64-box pile faster or slower? (numbers depend on your CPU)"""
import time

import mujoco

BOXES = "".join(f'<body pos="{(i % 4) * 0.12} {(i // 4 % 4) * 0.12} {0.1 + (i // 16) * 0.12}">'
                f'<freejoint/><geom type="box" size="0.05 0.05 0.05"/></body>' for i in range(64))
XML = f'<mujoco><worldbody><geom type="plane" size="2 2 0.1"/>{BOXES}</worldbody></mujoco>'


def measure(label, **opt):
    model = mujoco.MjModel.from_xml_string(XML)
    for key, value in opt.items():
        setattr(model.opt, key, value)              # e.g. model.opt.iterations = 10
    best = 0.0
    for _ in range(3):                              # best of 3 runs: less noise from other programs
        data = mujoco.MjData(model)
        start = time.perf_counter()
        while data.time < 1.5:                      # the boxes fall, collide and settle
            mujoco.mj_step(model, data)
        best = max(best, data.time / (time.perf_counter() - start))
    print(f"{label:30s} {best:6.1f} x real time  ({best / model.opt.timestep:7,.0f} steps/s)")


measure("default (Euler, Newton, 2 ms)")
measure("timestep 4 ms", timestep=0.004)
measure("iterations 100 -> 5", iterations=5)
measure("integrator implicitfast", integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
measure("integrator RK4", integrator=mujoco.mjtIntegrator.mjINT_RK4)
measure("cone elliptic", cone=mujoco.mjtCone.mjCONE_ELLIPTIC)
measure("solver CG", solver=mujoco.mjtSolver.mjSOL_CG)
measure("solver PGS", solver=mujoco.mjtSolver.mjSOL_PGS)
measure("noslip_iterations 10", noslip_iterations=10)
