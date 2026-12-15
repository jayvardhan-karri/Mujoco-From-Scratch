"""Waypoint following: jump the setpoint to the next waypoint once we are close."""
import mujoco
import numpy as np

import quadlib as ql

WAYPOINTS = np.array([[0, 0, 1.5], [4, 0, 1.5], [4, 4, 2.5], [0, 4, 2.5], [0, 0, 1.0]])
ACCEPT_RADIUS = 0.3   # [m] "close enough" to count a waypoint as reached


def fly_waypoints(waypoints=WAYPOINTS, radius=ACCEPT_RADIUS, max_time=30.0):
    model, data = ql.load_quadrotor()
    ctrl = ql.FlightController(model, dt=0.004)
    n_sub = round(ctrl.dt / model.opt.timestep)
    index, yaw_ref, log, reached = 0, 0.0, [], []
    while data.time < max_time:
        s = ql.read_state(data)
        target = waypoints[index]
        if np.linalg.norm(target - s["pos"]) < radius:
            reached.append((index, data.time))
            if index == len(waypoints) - 1:
                break                                   # last waypoint: done
            index += 1
            target = waypoints[index]
            # face the direction of travel (only if the move is mostly horizontal)
            step = target - s["pos"]
            if np.linalg.norm(step[:2]) > 0.5:
                yaw_ref = np.arctan2(step[1], step[0])
        data.ctrl[:] = ctrl.update(s, target, yaw_ref=yaw_ref)
        mujoco.mj_step(model, data, n_sub)
        log.append([data.time, *s["pos"], *target])
    return np.array(log), reached


if __name__ == "__main__":       # only runs when this file is executed directly
    log, reached = fly_waypoints()
    for index, t in reached:
        print(f"reached waypoint {index} {WAYPOINTS[index]} at t = {t:5.2f} s")
