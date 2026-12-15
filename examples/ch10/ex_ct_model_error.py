"""Exercise solution: computed-torque control when the controller's model is 20 % wrong."""
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda(torque=True)
HOME = model.key("home").qpos[:7].copy()
GOAL = np.array([0.6, 0.5, -0.3, -1.6, 0.4, 2.0, 0.0])
T, KP, KD = 1.5, 100.0, 20.0
M = np.zeros((model.nv, model.nv))

for scale in [1.0, 0.8, 1.2]:            # the controller believes masses are scale x true
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    worst = 0.0
    while data.time < 2.5:
        mujoco.mj_step1(model, data)
        s = min(data.time / T, 1.0)
        d = GOAL - HOME
        q_d = HOME + d * (10 * s**3 - 15 * s**4 + 6 * s**5)
        qd_d = d * (30 * s**2 - 60 * s**3 + 30 * s**4) / T if data.time < T else 0 * d
        qdd_d = d * (60 * s - 180 * s**2 + 120 * s**3) / T**2 if data.time < T else 0 * d
        e, e_dot = q_d - data.qpos[:7], qd_d - data.qvel[:7]
        mujoco.mj_fullM(model, data, M)
        tau = scale * (M[:7, :7] @ (qdd_d + KP * e + KD * e_dot) + data.qfrc_bias[:7])
        data.ctrl[:7] = tau - data.qfrc_passive[:7]
        mujoco.mj_step2(model, data)
        worst = max(worst, np.abs(e).max())
    print(f"model scale {scale:.1f}: max error {worst:.4f} rad, "
          f"final error {np.abs(e).max():.5f} rad")
