"""Chapter 14 quiz solution: how much faster than real time can each bridge run?

Real-time factor (RTF) = simulated seconds / wall-clock seconds. A bridge ticking at a
fixed rate needs RTF > 1 (with margin) to keep up with real time.
"""
import time
from pathlib import Path

from bridge_core import ArmSim, DroneSim

HERE = Path(__file__).resolve().parent
MENAGERIE = HERE.parents[1] / "third_party" / "mujoco_menagerie"

for label, sim in [("two-link arm", ArmSim(HERE / "two_link_arm.xml")),
                   ("Skydio X2", DroneSim(MENAGERIE / "skydio_x2" / "scene.xml"))]:
    start = time.perf_counter()
    for _ in range(1000):                 # 1000 bridge ticks of 10 ms = 10 s of sim time
        sim.advance(0.01)
        if isinstance(sim, ArmSim):
            sim.joint_state()
        else:
            sim.odometry(), sim.imu()
    wall = time.perf_counter() - start
    print(f"{label:13s}: {sim.time:.1f} s simulated in {wall:.3f} s wall -> RTF ~ {sim.time / wall:.0f}x")
