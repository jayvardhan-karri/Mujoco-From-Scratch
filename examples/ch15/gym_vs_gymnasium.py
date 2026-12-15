"""Old gym (<=0.25) vs Gymnasium: the reset/step signatures you will see in old tutorials."""
import gymnasium as gym

env = gym.make("InvertedPendulum-v5")
obs, info = env.reset(seed=0)                    # old gym: obs = env.reset()
print("reset ->", type(obs).__name__, obs.shape, "+ info dict")

action = env.action_space.sample()
result = env.step(action)                        # old gym: obs, reward, done, info
print("step returns", len(result), "values: obs, reward, terminated, truncated, info")
obs, reward, terminated, truncated, info = result
done = terminated or truncated                   # what old code called 'done'
print("reward =", reward, " done =", done)
env.close()
