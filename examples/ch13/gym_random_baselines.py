"""Lesson 13.2 quiz: random-policy baselines for two Gymnasium MuJoCo environments."""
import gymnasium as gym
import numpy as np

for env_id in ["InvertedPendulum-v5", "HalfCheetah-v5"]:
    env = gym.make(env_id)
    env.action_space.seed(0)
    returns, lengths = [], []
    for episode in range(20):
        obs, info = env.reset(seed=episode)
        total, steps, done = 0.0, 0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            total, steps = total + reward, steps + 1
            done = terminated or truncated
        returns.append(total)
        lengths.append(steps)
    print(f"{env_id:20s} mean return {np.mean(returns):8.1f} +- {np.std(returns):5.1f}, "
          f"episode lengths {min(lengths)}..{max(lengths)}")
    env.close()
