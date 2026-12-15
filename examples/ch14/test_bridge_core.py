"""Exercise the ROS-free core of the bridge exactly as the ROS node would.

The 'timer' here is a plain for-loop: every 10 ms of simulated time we
(1) apply the latest command, (2) advance the sim, (3) read what we'd publish.
"""
from pathlib import Path

import numpy as np

from bridge_core import ArmSim, DroneSim, quat_wxyz_to_xyzw, sim_time_to_stamp

HERE = Path(__file__).resolve().parent
MENAGERIE = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"

PERIOD = 0.01  # 100 Hz bridge rate

# --- arm: what /joint_states would contain -------------------------------
arm = ArmSim(HERE / "two_link_arm.xml")
print("joints:", arm.joint_names, " actuators:", arm.actuator_names)
arm.set_ctrl([0.8, -1.2])          # as if a Float64MultiArray arrived
for tick in range(1, 201):          # 2 seconds
    arm.advance(PERIOD)
    if tick % 50 == 0:
        js = arm.joint_state()
        sec, nsec = sim_time_to_stamp(arm.time)
        pos = np.round(js["position"], 3)
        print(f"/clock {sec}.{nsec:09d}  position={pos}  effort={np.round(js['effort'], 2)}")

try:
    arm.set_ctrl([0.1, 0.2, 0.3])   # wrong length -> clear error, not a crash later
except ValueError as e:
    print("ValueError:", e)

# --- drone: what /odom and /imu would contain ------------------------------
drone = DroneSim(MENAGERIE / "skydio_x2" / "scene.xml")
drone.advance(1.0)
odom, imu = drone.odometry(), drone.imu()
print("odom position   :", np.round(odom["position"], 3))
print("odom orientation:", np.round(odom["orientation_xyzw"], 3), "(x, y, z, w)")
print("imu accel       :", np.round(imu["linear_acceleration"], 2))

# sanity check: body-frame linear velocity == R^T * (world velocity of the free joint)
drone.data.qvel[:3] = [1.0, 0.0, 0.0]   # push it along world +x ...
drone.data.qvel[3:] = [0.0, 0.0, 0.5]   # ... while yawing
drone.advance(0.5)
R = drone.data.xmat[drone.body_id].reshape(3, 3)
v_world = drone.data.qvel[:3]
print("twist linear (body):", np.round(drone.odometry()["linear_velocity_body"], 4))
print("R^T @ v_world       :", np.round(R.T @ v_world, 4))
print("wxyz [1,0,0,0] -> xyzw", quat_wxyz_to_xyzw([1, 0, 0, 0]))
