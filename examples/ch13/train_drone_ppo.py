# check_site: skip   (trains for many minutes; evaluate the result with eval_drone_ppo.py)
r"""Lesson 13.4: train PPO (Stable-Baselines3) on the drone-hover environment from 13.3.

Usage (from the project root):
    cd examples\ch13
    ..\..\.venv\Scripts\python.exe train_drone_ppo.py --mode residual --steps 1200000 --n-envs 8
"""
import argparse
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from drone_hover_env import DroneHoverEnv

HERE = Path(__file__).resolve().parent


class SaveVecNormalize(BaseCallback):
    """Called by EvalCallback on every new best model: save the matching normalization stats."""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_step(self):
        self.model.get_vec_normalize_env().save(self.path)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["absolute", "residual"], default="residual")
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=4)    # the author used 8 on 16 threads
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)     # a small network trains fastest with few threads; leaves CPUs for the envs

    run_dir = HERE / "runs" / f"hover_{args.mode}"
    env_kwargs = {"action_mode": args.mode}

    # n_envs copies of the env, each in its own process. make_vec_env also wraps each
    # copy in a Monitor, which logs every episode's return and length to a CSV file.
    venv = make_vec_env(DroneHoverEnv, n_envs=args.n_envs, seed=args.seed,
                        env_kwargs=env_kwargs, vec_env_cls=SubprocVecEnv,
                        monitor_dir=str(run_dir / "monitor"))
    # Normalize observations and rewards with running mean/std (a big help for PPO).
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # A separate env for evaluation. EvalCallback copies the training env's
    # normalization statistics into it before every evaluation.
    eval_env = make_vec_env(DroneHoverEnv, n_envs=1, seed=args.seed + 1000, env_kwargs=env_kwargs)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
    eval_cb = EvalCallback(eval_env, eval_freq=max(50_000 // args.n_envs, 1), n_eval_episodes=10,
                           log_path=str(run_dir), best_model_save_path=str(run_dir),
                           deterministic=True,
                           callback_on_new_best=SaveVecNormalize(str(run_dir / "best_vecnormalize.pkl")))

    model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=256, n_epochs=10,
                learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                policy_kwargs={"net_arch": [128, 128]}, seed=args.seed, device="cpu",
                verbose=1)
    # Log to the terminal and to run_dir/progress.csv (+ TensorBoard if it is installed).
    formats = ["stdout", "csv"]
    try:
        import tensorboard  # noqa: F401  (optional: pip install tensorboard)
        formats.append("tensorboard")
    except ImportError:
        pass
    model.set_logger(configure(str(run_dir), formats))
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=eval_cb)
    minutes = (time.time() - t0) / 60
    model.save(run_dir / "final_model")
    venv.save(str(run_dir / "vecnormalize.pkl"))     # save the normalization statistics too!
    print(f"done: {model.num_timesteps} steps in {minutes:.1f} min "
          f"({model.num_timesteps / (minutes * 60):.0f} steps/s)")
    venv.close()
    eval_env.close()


if __name__ == "__main__":       # required: SubprocVecEnv starts new processes (Windows!)
    main()
