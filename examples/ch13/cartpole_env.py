"""Chapter 13 quiz: the hand-written cart-pole of lesson 13.1 as a Gymnasium env, checked and trained."""
import gymnasium as gym
import mujoco
import numpy as np
import torch
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

XML = """
<mujoco>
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


class CartPoleEnv(gym.Env):
    def __init__(self, frame_skip=10, max_steps=500):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.frame_skip, self.max_steps = frame_skip, max_steps
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float64)

    def _get_obs(self):
        return np.concatenate([self.data.qpos, self.data.qvel])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.np_random.uniform(-0.05, 0.05, size=2)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        self.data.ctrl[:] = np.clip(action, -1.0, 1.0)
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.steps += 1
        obs = self._get_obs()
        terminated = bool(abs(obs[1]) > 0.2 or abs(obs[0]) > 0.9)
        truncated = self.steps >= self.max_steps
        return obs, 1.0, terminated, truncated, {}


if __name__ == "__main__":
    torch.set_num_threads(2)
    check_env(CartPoleEnv())                 # prints the same harmless warnings as in 13.3
    print("check_env passed")
    env = Monitor(CartPoleEnv())
    model = PPO("MlpPolicy", env, seed=0, device="cpu")
    print("before: mean return %.1f" % evaluate_policy(model, env, n_eval_episodes=10)[0])
    model.learn(total_timesteps=30_000)
    print("after 30k steps: mean return %.1f" % evaluate_policy(model, env, n_eval_episodes=10)[0])
