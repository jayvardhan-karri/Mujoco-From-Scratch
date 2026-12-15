"""Lesson 13.3 (alternative): the same hover task built on Gymnasium's MujocoEnv base class.

MujocoEnv loads the XML, creates model/data, handles frame skip, reset and rendering for you.
Shorter, but more is hidden. Simplified: no domain randomization, no target marker.
"""
from pathlib import Path

import mujoco
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco import MujocoEnv

X2_SCENE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie" / "skydio_x2" / "scene.xml"


class DroneHoverMujocoEnv(MujocoEnv):
    metadata = {"render_modes": ["human", "rgb_array", "depth_array", "rgbd_tuple"],
                "render_fps": 50}                      # must equal 1 / dt

    def __init__(self, **kwargs):
        obs_space = spaces.Box(-np.inf, np.inf, shape=(18,), dtype=np.float64)
        MujocoEnv.__init__(self, str(X2_SCENE), frame_skip=2, observation_space=obs_space,
                           camera_name="track", **kwargs)
        self.target = np.array([0.0, 0.0, 1.0])
        # Note: MujocoEnv sets action_space from actuator_ctrlrange -> Box(0, 13, (4,)), not [-1, 1].

    def _get_obs(self):
        rot = self.data.body("x2").xmat
        return np.concatenate([self.target - self.data.qpos[:3], self.data.qvel[:3],
                               rot, self.data.sensor("body_gyro").data])

    def step(self, action):
        self.do_simulation(action, self.frame_skip)    # data.ctrl = action; mj_step x frame_skip
        obs = self._get_obs()
        dist = np.linalg.norm(obs[:3])
        reward = 1.0 - dist - 0.3 * (1.0 - obs[14])
        terminated = bool(self.data.qpos[2] < 0.1 or obs[14] < 0.0 or dist > 2.0)
        return obs, reward, terminated, False, {"dist": dist}   # TimeLimit wrapper truncates

    def reset_model(self):                             # called by MujocoEnv.reset()
        qpos = self.init_qpos.copy()
        qpos[:3] = self.target + self.np_random.uniform(-0.5, 0.5, size=3)
        self.set_state(qpos, self.init_qvel)           # writes qpos/qvel and calls mj_forward
        return self._get_obs()


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    env = DroneHoverMujocoEnv()
    check_env(env, skip_render_check=True)
    print("action space:", env.action_space)
    obs, _ = env.reset(seed=0)
    hover = env.model.key("hover").ctrl       # 3.25 N per motor
    for _ in range(50):
        obs, reward, terminated, truncated, info = env.step(hover)
    print(f"after 1 s of constant hover thrust: distance {info['dist']:.3f} m, reward {reward:.3f}")
