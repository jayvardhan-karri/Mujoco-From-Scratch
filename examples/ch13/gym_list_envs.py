"""Lesson 13.2: list Gymnasium's MuJoCo v5 environments with their spaces."""
import gymnasium as gym

names = sorted(env_id for env_id, spec in gym.registry.items()
               if env_id.endswith("-v5") and "mujoco" in str(spec.entry_point))
print(f"{'environment':26s} {'obs':>5s} {'act':>4s}  max_steps  dt [s]")
for env_id in names:
    env = gym.make(env_id)
    print(f"{env_id:26s} {env.observation_space.shape[0]:5d} {env.action_space.shape[0]:4d}"
          f"  {env.spec.max_episode_steps:9d}  {env.unwrapped.dt:.3f}")
    env.close()
