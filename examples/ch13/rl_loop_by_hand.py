"""Lesson 13.1: every RL concept as plain MuJoCo code (no RL library).

A cart-pole: observation, action, reward, reset with randomization, frame skip,
termination vs truncation, policy, return.
"""
import mujoco
import numpy as np

XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <body name="cart">
      <joint name="slide" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="box" size="0.1 0.05 0.03" mass="1"/>
      <body name="pole">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.6" size="0.02" mass="0.1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="slide" gear="10" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
FRAME_SKIP = 10            # 10 physics steps of 2 ms = one 20 ms decision (50 Hz)
MAX_STEPS = 500            # 500 decisions = 10 s, then the episode is truncated
rng = np.random.default_rng(seed=0)


def reset():
    mujoco.mj_resetData(model, data)
    data.qpos[:] = rng.uniform(-0.05, 0.05, size=2)    # randomized start state
    mujoco.mj_forward(model, data)
    return get_obs()


def get_obs():
    return np.concatenate([data.qpos, data.qvel])       # [x, angle, x_dot, angle_dot]


def step(action):
    data.ctrl[0] = np.clip(action, -1.0, 1.0)
    for _ in range(FRAME_SKIP):
        mujoco.mj_step(model, data)
    obs = get_obs()
    reward = 1.0                                         # +1 for every step the pole stays up
    terminated = abs(obs[1]) > 0.2 or abs(obs[0]) > 0.9  # pole fell or cart hit the end
    return obs, reward, terminated


def run_episode(policy, gamma=0.99):
    obs = reset()
    ret, disc_ret = 0.0, 0.0
    for t in range(MAX_STEPS):
        obs, reward, terminated = step(policy(obs))
        ret += reward
        disc_ret += gamma**t * reward
        if terminated:
            return ret, disc_ret, "terminated"
    return ret, disc_ret, "truncated"                    # time limit, not failure


def random_policy(obs):
    return rng.uniform(-1, 1)


def linear_policy(obs):                                  # hand-tuned weights
    return float(np.dot([1.0, 20.0, 1.0, 2.0], obs))


for name, policy in [("random", random_policy), ("linear", linear_policy)]:
    for episode in range(3):
        ret, disc, end = run_episode(policy)
        print(f"{name:6s} episode {episode}: return {ret:5.0f}  "
              f"discounted {disc:5.1f}  ({end})")
