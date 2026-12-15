"""Torque-controlled Panda: no torque vs. gravity compensation with data.qfrc_bias."""
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda(torque=True)        # actuator1..7 are now motors: ctrl = N m
hand = model.body("hand").id

for mode in ["zero torque", "gravity comp", "gravity comp + push"]:
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    start = data.body("hand").xpos.copy()
    while data.time < 2.0:
        mujoco.mj_step1(model, data)          # positions, velocities, M, qfrc_bias are now fresh
        if mode == "zero torque":
            data.ctrl[:7] = 0.0
        else:
            data.ctrl[:7] = data.qfrc_bias[:7]    # cancel gravity (+ Coriolis) exactly
        data.xfrc_applied[hand] = 0.0
        if mode.endswith("push") and 0.5 < data.time < 0.6:
            data.xfrc_applied[hand, :3] = [0, 20, 0]  # 20 N sideways shove for 0.1 s
        mujoco.mj_step2(model, data)          # finish the step with our torques
    moved = data.body("hand").xpos - start
    print(f"{mode:20s} hand moved {np.round(moved, 3)} m, "
          f"speed now {np.linalg.norm(data.qvel[:7]):.3f} rad/s")
