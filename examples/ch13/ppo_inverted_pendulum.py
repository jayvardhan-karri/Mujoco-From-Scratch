"""Lesson 13.4: a first PPO run on a built-in env that learns in about a minute.

InvertedPendulum-v5: reward +1 per step while the pole is up, episodes truncated at 1000 steps.
"""
import time
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent

env = Monitor(gym.make("InvertedPendulum-v5"))     # Monitor records true episode returns
model = PPO("MlpPolicy", env, seed=0, device="cpu", verbose=0)

mean, std = evaluate_policy(model, env, n_eval_episodes=10)
print(f"before training : mean return {mean:7.1f} +- {std:.1f}")

t0 = time.time()
for chunk in range(3):
    model.learn(total_timesteps=20_000, reset_num_timesteps=False)
    mean, std = evaluate_policy(model, env, n_eval_episodes=10)
    print(f"after {model.num_timesteps:6d} steps: mean return {mean:7.1f} +- {std:.1f}"
          f"   ({time.time() - t0:.0f} s)")

model.save(HERE / "ppo_inverted_pendulum")      # writes ppo_inverted_pendulum.zip
loaded = PPO.load(HERE / "ppo_inverted_pendulum", device="cpu")
obs, _ = env.reset(seed=123)
action, _ = loaded.predict(obs, deterministic=True)
print("loaded model, first action:", action)
env.close()
