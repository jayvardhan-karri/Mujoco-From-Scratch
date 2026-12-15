"""Chapter 13 quiz: how robust is the trained hover policy to sensor noise it never saw in training?"""
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from drone_hover_env import DroneHoverEnv

RUN = Path(__file__).resolve().parent / "runs" / "hover_residual"


class NoisyObservation(gym.ObservationWrapper):
    """Add Gaussian noise with standard deviation `std` to every observation."""

    def __init__(self, env, std):
        super().__init__(env)
        self.std = std

    def observation(self, obs):
        return obs + self.np_random.normal(0.0, self.std, size=obs.shape)


model = PPO.load(RUN / "best_model", device="cpu")
vecnorm = VecNormalize.load(str(RUN / "best_vecnormalize.pkl"),
                            DummyVecEnv([lambda: DroneHoverEnv(action_mode="residual")]))
vecnorm.training = False

for std in (0.0, 0.01, 0.03, 0.1):
    env = NoisyObservation(DroneHoverEnv(action_mode="residual"), std)
    failures, errors = 0, []
    for ep in range(10):
        obs, _ = env.reset(seed=500 + ep)
        while True:
            action, _ = model.predict(vecnorm.normalize_obs(obs), deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        failures += terminated
        errors.append(info["dist"])                  # true distance (info is noise-free)
    print(f"noise std {std:4.2f}: failures {failures}/10, final distance "
          f"median {np.median(errors):.3f} m, worst {np.max(errors):.3f} m")
