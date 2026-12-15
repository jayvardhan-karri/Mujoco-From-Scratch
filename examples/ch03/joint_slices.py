from pathlib import Path

import mujoco
import numpy as np

np.set_printoptions(precision=3, suppress=True)

model = mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "joint_zoo.xml"))
data = mujoco.MjData(model)
model.opt.gravity[:] = 0                    # no gravity: easier to see what happens

j = 3                                        # the free joint (4th joint, id 3)
qadr = model.jnt_qposadr[j]                  # where its numbers start in qpos -> 6
vadr = model.jnt_dofadr[j]                   # where its numbers start in qvel -> 5

pose = data.qpos[qadr:qadr + 7]              # VIEW: x y z qw qx qy qz
twist = data.qvel[vadr:vadr + 6]             # VIEW: vx vy vz wx wy wz

pose[0:3] = [3.0, 0.0, 2.0]                  # writes straight into data.qpos
pose[3:7] = [np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)]   # yaw 45 degrees
twist[:] = [0.5, 0, 0, 0, 0, 1.0]            # move +x at 0.5 m/s, spin 1 rad/s about z

# The ball joint: 4 numbers in qpos (a quaternion), 3 in qvel
ball_q = data.qpos[model.jnt_qposadr[2]:model.jnt_qposadr[2] + 4]
ball_q[:] = [np.cos(np.pi / 12), np.sin(np.pi / 12), 0, 0]  # tilt 30 degrees about x

print("all of qpos:", data.qpos.size, "numbers; all of qvel:", data.qvel.size, "numbers")
print("free joint pose before:", pose)
mujoco.mj_step(model, data, 1000)            # 1000 steps of 0.002 s = 2 s
print("free joint pose after: ", pose)        # the view shows the new values
print("ball joint quaternion: ", ball_q)
print("free joint quaternion length:", np.linalg.norm(pose[3:7]).round(6))
