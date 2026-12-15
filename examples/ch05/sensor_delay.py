"""Simulating sensor latency with a FIFO buffer (collections.deque)."""
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "pendulum.xml"))
KP, KD, TARGET = 40.0, 6.4, 1.0


def run(delay_steps, duration=3.0):
    data = mujoco.MjData(model)
    # The buffer holds the last delay_steps+1 measurements; [0] is the oldest.
    buffer = deque([(0.0, 0.0)] * (delay_steps + 1), maxlen=delay_steps + 1)
    peak, late_error = 0.0, 0.0
    while data.time < duration:
        buffer.append((data.qpos[0], data.qvel[0]))     # newest measurement in...
        q_meas, qdot_meas = buffer[0]                    # ...but we act on the oldest
        # (gravity compensation uses the true state here, to isolate the PD part)
        data.ctrl[0] = KP * (TARGET - q_meas) - KD * qdot_meas + data.qfrc_bias[0]
        mujoco.mj_step(model, data)
        peak = max(peak, data.qpos[0])
        if data.time > duration - 1.0:                   # how calm is the last second?
            late_error = max(late_error, abs(TARGET - data.qpos[0]))
    return peak, late_error


for delay_ms in [0, 10, 20, 40, 60, 80]:
    steps = round(delay_ms / 1000 / model.opt.timestep)
    peak, late_error = run(steps)
    print(f"delay {delay_ms:3d} ms ({steps:2d} steps): peak {peak:6.3f} rad,"
          f" worst error in last second {late_error:.3f} rad")
