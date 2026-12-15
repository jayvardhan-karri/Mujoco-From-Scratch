"""mj_inverse: 'which forces produce this acceleration?' -- and a check with mj_forward."""
import mujoco
import numpy as np

from panda_utils import load_panda

model, data = load_panda(torque=True)
np.set_printoptions(precision=3, suppress=True)
data.qpos[:7] = [0.2, 0.3, -0.1, -1.8, 0.1, 1.9, 0.5]
data.qvel[:7] = [0.5, -0.3, 0.2, 0.4, -0.6, 0.3, 1.0]      # moving, so Coriolis terms matter
qacc_wanted = np.zeros(model.nv)
qacc_wanted[:7] = [1.0, -2.0, 0.5, 1.5, 0.0, -1.0, 2.0]

# 1) by hand:  tau = M qacc + qfrc_bias - qfrc_passive
mujoco.mj_forward(model, data)                 # fills M, qfrc_bias, qfrc_passive for this state
M = np.zeros((model.nv, model.nv))
mujoco.mj_fullM(model, data, M)
tau_hand = M @ qacc_wanted + data.qfrc_bias - data.qfrc_passive

# 2) with mj_inverse (set qacc first!)
data.qacc[:] = qacc_wanted
mujoco.mj_inverse(model, data)
print("by hand   :", tau_hand[:7])
print("mj_inverse:", data.qfrc_inverse[:7])

# 3) apply those torques and let forward dynamics compute the acceleration
data.ctrl[:7] = data.qfrc_inverse[:7]
mujoco.mj_forward(model, data)
print("resulting qacc:", data.qacc[:7])
print("wanted qacc   :", qacc_wanted[:7])
