"""Lesson 13.4: evaluate a trained hover policy (from train_drone_ppo.py) and record a video.

Usage: .venv\\Scripts\\python.exe examples\\ch13\\eval_drone_ppo.py [--mode residual|absolute]
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from drone_hover_env import DroneHoverEnv

HERE = Path(__file__).resolve().parent
IMG = HERE.parents[1] / "site" / "img" / "ch13"


def run_episode(env, policy, seed, frames=None):
    obs, _ = env.reset(seed=seed)
    dists = []
    while True:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        dists.append(info["dist"])
        if frames is not None and env.steps % 2 == 0:       # 25 fps video
            frames.append(env.render())
        if terminated or truncated:
            return np.array(dists), terminated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["absolute", "residual"], default="residual")
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    run_dir = HERE / "runs" / f"hover_{args.mode}"

    env = DroneHoverEnv(action_mode=args.mode, render_mode="rgb_array", width=480, height=352)
    model = PPO.load(run_dir / "best_model", device="cpu")
    # Load the observation-normalization statistics saved together with the best model.
    vecnorm = VecNormalize.load(str(run_dir / "best_vecnormalize.pkl"),
                                DummyVecEnv([lambda: DroneHoverEnv(action_mode=args.mode)]))
    vecnorm.training = False

    def ppo_policy(obs):
        action, _ = model.predict(vecnorm.normalize_obs(obs), deterministic=True)
        return action

    hover = np.zeros(4) if args.mode == "residual" else np.full(4, 2 * 3.2496 / 13 - 1)

    def constant_hover_policy(obs):                       # baseline: hover thrust, no feedback
        return hover

    for name, policy in [("PPO policy", ppo_policy), ("constant hover thrust", constant_hover_policy)]:
        finals, crashes, lengths = [], 0, []
        for ep in range(args.episodes):
            dists, terminated = run_episode(env, policy, seed=10_000 + ep)
            crashes += terminated
            lengths.append(len(dists))
            finals.append(dists[-50:].mean())                  # mean distance, last second
        print(f"{name:22s}: failures {crashes}/{args.episodes}, mean length {np.mean(lengths):5.0f}"
              f" steps, distance in last second {np.median(finals):.3f} m (median), "
              f"{np.max(finals):.3f} m (worst)")

    frames = []
    for ep in range(3):                                       # video: 3 episodes
        run_episode(env, ppo_policy, seed=20_000 + ep, frames=frames)
    imageio.mimsave(IMG / f"hover_{args.mode}.mp4", frames, fps=25, quality=5)
    print(f"saved hover_{args.mode}.mp4 ({len(frames)} frames)")
    env.close()


if __name__ == "__main__":
    main()
