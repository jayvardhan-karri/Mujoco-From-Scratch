"""Fly the quadrotor yourself: keyboard 'sticks' -> attitude controller -> mixer.

Keys (click the viewer window first):
  Up / Down arrows      pitch nose down / up  (fly forward / backward)
  Left / Right arrows   roll left / right
  Home / End            turn (yaw) left / right by 15 degrees
  Page Up / Page Down   climb / descend 0.25 m
  Space                 level out (roll = pitch = 0)
"""
import time

import mujoco
import mujoco.viewer
import numpy as np

import quadlib as ql

# GLFW key codes (the numbers the viewer passes to key_callback)
KEY_SPACE, KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 32, 262, 263, 264, 265
KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_HOME, KEY_END = 266, 267, 268, 269

sticks = {"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "z": 1.0}   # degrees / metres


def key_callback(keycode):
    if keycode == KEY_UP:
        sticks["pitch"] = min(sticks["pitch"] + 5, 30)
    elif keycode == KEY_DOWN:
        sticks["pitch"] = max(sticks["pitch"] - 5, -30)
    elif keycode == KEY_LEFT:
        sticks["roll"] = max(sticks["roll"] - 5, -30)
    elif keycode == KEY_RIGHT:
        sticks["roll"] = min(sticks["roll"] + 5, 30)
    elif keycode == KEY_HOME:
        sticks["yaw"] += 15
    elif keycode == KEY_END:
        sticks["yaw"] -= 15
    elif keycode == KEY_PAGE_UP:
        sticks["z"] += 0.25
    elif keycode == KEY_PAGE_DOWN:
        sticks["z"] = max(sticks["z"] - 0.25, 0.2)
    elif keycode == KEY_SPACE:
        sticks["roll"] = sticks["pitch"] = 0.0
    print("sticks:", sticks)


model, data = ql.load_quadrotor()
mass = ql.total_mass(model)
mixer = ql.Mixer(ql.allocation_matrix(model), 0.0, 6.0)
attitude = ql.AttitudeController(ql.body_inertia(model))
altitude = ql.PID(kp=16, ki=4, kd=8)
dt_ctrl = 0.004
n_sub = round(dt_ctrl / model.opt.timestep)
quad_id = model.body("quad").id

print(__doc__)
with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING   # follow the drone
    viewer.cam.trackbodyid = quad_id
    viewer.cam.distance = 3.0
    while viewer.is_running():
        tic = time.time()
        s = ql.read_state(data)
        quat_des = ql.quat_from_euler(*np.radians([sticks["roll"], sticks["pitch"], sticks["yaw"]]))
        R = data.xmat[quad_id].reshape(3, 3)
        acc_z = altitude.update(sticks["z"] - s["pos"][2], -s["vel"][2], dt_ctrl)
        thrust = mass * (ql.G + acc_z) / max(R[2, 2], 0.5)
        torque = attitude.torque(s["quat"], s["omega"], quat_des, dt_ctrl)
        data.ctrl[:] = mixer.mix(thrust, torque)
        mujoco.mj_step(model, data, n_sub)
        viewer.sync()
        time.sleep(max(0.0, dt_ctrl - (time.time() - tic)))   # run in real time
