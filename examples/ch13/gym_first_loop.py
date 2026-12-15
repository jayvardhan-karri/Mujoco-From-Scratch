"""Lesson 13.2: the standard Gymnasium loop on Hopper-v5 with a random policy."""
import gymnasium as gym
import numpy as np

env = gym.make("Hopper-v5")
print("observation space:", env.observation_space)
print("action space     :", env.action_space)

obs, info = env.reset(seed=42)       # seeds the env's random generator (initial states)
env.action_space.seed(42)              # seeds action_space.sample() separately
print("first observation:", np.round(obs, 3))
print("reset info       :", info)

episode_return, episode_len, returns, lengths = 0.0, 0, [], []
for t in range(2000):
    action = env.action_space.sample()                 # random policy
    obs, reward, terminated, truncated, info = env.step(action)
    episode_return += reward
    episode_len += 1
    if terminated or truncated:
        returns.append(episode_return)
        lengths.append(episode_len)
        obs, info = env.reset()
        episode_return, episode_len = 0.0, 0

print(f"\n{len(returns)} episodes in 2000 steps")
print("returns:", np.round(returns[:8], 1), "...")
print("lengths:", lengths[:8], "...")
print(f"mean return {np.mean(returns):.1f}, last info keys: {sorted(info)}")
env.close()
