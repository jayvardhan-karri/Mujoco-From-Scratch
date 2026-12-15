"""Lesson 13.2: a Gymnasium MuJoCo env is just MjModel + MjData + a few functions."""
import gymnasium as gym
import numpy as np

env = gym.make("Hopper-v5")
print("wrappers:", env)                          # gym.make adds a few wrappers around the env
raw = env.unwrapped                             # the actual HopperEnv object
model, data = raw.model, raw.data               # ordinary mujoco.MjModel / MjData
print("types   :", type(model).__name__, type(data).__name__)
print(f"timestep {model.opt.timestep} s x frame_skip {raw.frame_skip} = dt {raw.dt} s")
print("nq, nv, nu:", model.nq, model.nv, model.nu)
print("joints   :", [model.joint(i).name for i in range(model.njnt)])
print("actuated joints:", [model.joint(j).name for j in model.actuator_trnid[:, 0]],
      "ctrlrange", model.actuator_ctrlrange[0])

obs, _ = env.reset(seed=0)
env.action_space.seed(0)                        # the action space has its own random generator
# Hopper's observation = qpos without the x position, then qvel (clipped to +-10)
manual = np.concatenate([data.qpos[1:], np.clip(data.qvel, -10, 10)])
print("obs == [qpos[1:], qvel]?", np.allclose(obs, manual))

t0 = data.time
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(f"one env.step advanced data.time by {data.time - t0:.3f} s, ctrl = {np.round(data.ctrl, 3)}")

# data is the live simulation state: read anything you like, even if it is not in obs
print("foot position (world):", np.round(data.body("foot").xpos, 3), " ncon =", data.ncon)
env.close()
