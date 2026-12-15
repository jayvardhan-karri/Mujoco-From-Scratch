"""Lesson 13.3: a Gymnasium environment for hovering the Skydio X2 (MuJoCo Menagerie).

Task: fly to a target point 1 m above the floor and stay there, upright and calm.
Written as a plain gymnasium.Env so that every MuJoCo call is visible.
Run this file directly to check the environment and roll out a random policy.
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
X2_SCENE = MENAGERIE / "skydio_x2" / "scene.xml"


class DroneHoverEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, render_mode=None, frame_skip=2, max_steps=500,
                 action_mode="absolute", randomize=True, width=320, height=240):
        # --- model: the Menagerie X2 scene plus a red sphere marking the target ---
        self.target = np.array([0.0, 0.0, 1.0])
        spec = mujoco.MjSpec.from_file(str(X2_SCENE))
        spec.worldbody.add_site(name="target", pos=self.target, size=[0.05, 0, 0],
                                rgba=[1, 0, 0, 0.5])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        self.frame_skip = frame_skip                  # mj_steps per env step
        self.dt = frame_skip * self.model.opt.timestep  # 2 x 0.01 s = 0.02 s -> 50 Hz control
        self.max_steps = max_steps                    # 500 steps = 10 s, then truncate
        self.action_mode = action_mode                # "absolute" or "residual" (see 13.4)
        self.randomize = randomize
        self.render_mode = render_mode
        self._renderer, self._size = None, (height, width)

        self.body_id = self.model.body("x2").id
        self.nominal_mass = self.model.body_mass[self.body_id]
        self.nominal_inertia = self.model.body_inertia[self.body_id].copy()
        self.ctrl_lo, self.ctrl_hi = self.model.actuator_ctrlrange.T   # 0 .. 13 N each
        self.hover_thrust = self.model.key("hover").ctrl.copy()          # ~3.25 N each

        # 4 normalized motor commands in [-1, 1]
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        # 3 pos error + 3 lin vel + 9 rotation matrix + 3 body angular velocity = 18
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(18,), dtype=np.float64)

    # ---------------------------------------------------------------- helpers
    def _action_to_ctrl(self, action):
        a = np.clip(action, -1.0, 1.0)
        if self.action_mode == "residual":            # a = 0 means "hover thrust"
            ctrl = self.hover_thrust * (1.0 + 0.8 * a)
        else:                                          # a = -1 -> 0 N, a = +1 -> 13 N
            ctrl = self.ctrl_lo + 0.5 * (a + 1.0) * (self.ctrl_hi - self.ctrl_lo)
        return np.clip(ctrl, self.ctrl_lo, self.ctrl_hi)

    def _get_obs(self):
        pos_err = self.target - self.data.qpos[0:3]
        lin_vel = self.data.qvel[0:3]                       # world frame
        rot = self.data.xmat[self.body_id]                  # 3x3 body->world, flattened (9,)
        ang_vel = self.data.sensor("body_gyro").data        # body frame, rad/s
        return np.concatenate([pos_err, lin_vel, rot, ang_vel])

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)                      # seeds self.np_random
        mujoco.mj_resetData(self.model, self.data)
        rng = self.np_random
        if self.randomize:                            # domain randomization
            scale = rng.uniform(0.9, 1.1)             # +-10 % mass (and inertia)
            self.model.body_mass[self.body_id] = scale * self.nominal_mass
            self.model.body_inertia[self.body_id] = scale * self.nominal_inertia
        start = self.target + rng.uniform([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
        rpy = rng.uniform(-0.3, 0.3, size=3)          # roll/pitch/yaw in rad
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, rpy, "xyz")
        self.data.qpos[0:3], self.data.qpos[3:7] = start, quat
        self.data.qvel[:] = rng.uniform(-0.2, 0.2, size=6)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        self.data.ctrl[:] = self._action_to_ctrl(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        obs = self._get_obs()
        dist = np.linalg.norm(obs[0:3])
        up_z = obs[3 + 3 + 8]                          # R[2,2]: body z-axis . world z-axis
        reward = (1.0                                  # alive bonus
                  - 1.0 * dist                         # get to the target
                  - 0.3 * (1.0 - up_z)                 # stay upright
                  - 0.05 * np.linalg.norm(obs[15:18])  # don't spin
                  - 0.05 * np.linalg.norm(obs[3:6])    # don't rush around
                  - 0.01 * float(np.sum(np.square(action))))  # effort
        crashed = self.data.qpos[2] < 0.1
        flipped = up_z < 0.0
        out_of_bounds = dist > 2.0
        terminated = bool(crashed or flipped or out_of_bounds)
        if terminated:
            reward -= 10.0                             # make failure clearly bad
        truncated = self.steps >= self.max_steps
        info = {"dist": dist, "crashed": crashed, "flipped": flipped, "out": out_of_bounds}
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, *self._size)
            self._camera = mujoco.MjvCamera()             # a free camera looking at the target
            self._camera.lookat[:] = self.target
            self._camera.distance, self._camera.azimuth, self._camera.elevation = 2.6, 135, -20
        self._renderer.update_scene(self.data, camera=self._camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    env = DroneHoverEnv(render_mode="rgb_array")
    check_env(env)                                     # raises if the API is violated
    print("check_env passed")
    print("observation space:", env.observation_space)
    print("action space     :", env.action_space)

    obs, info = env.reset(seed=0)
    total, steps = 0.0, 0
    while True:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total, steps = total + reward, steps + 1
        if terminated or truncated:
            break
    why = [k for k in ("crashed", "flipped", "out") if info[k]] or ["time limit"]
    print(f"random policy: {steps} steps, return {total:.1f}, ended by {why}")
    print("frame shape:", env.render().shape)
    env.close()
