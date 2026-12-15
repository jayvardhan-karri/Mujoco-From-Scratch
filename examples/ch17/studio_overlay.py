"""studio_overlay.py - overlay toolbox shared by lessons 17.6-17.9 (no window needed).

  OverlayFrame   what the overlay shows that is NOT in mjData (made by the sim thread)
  SharedSlot     lock-protected hand-over of the newest frame to the viewer thread
  Trail          recent drone positions
  marker_geoms   3D markers as a list of MjvGeom (waypoints, trail, line to the target)
  copy_to_scene  put such a list into an MjvScene (the classic viewer's user_scn)
  FollowCamera   smooth chase camera for any MjvCamera (camera_pose: did the user move it?)
  status_rows    the text of the status panel
"""
import dataclasses
import threading

import mujoco
import numpy as np

GREY = np.array([0.75, 0.78, 0.82, 0.6], np.float32)
MAGENTA = np.array([0.95, 0.15, 0.6, 1.0], np.float32)
CYAN = np.array([0.1, 0.8, 0.95, 0.9], np.float32)


@dataclasses.dataclass(frozen=True)
class OverlayFrame:
    t: float                    # simulation time [s]
    pos: np.ndarray             # drone position [m]
    yaw: float                  # heading [rad]
    speed: float                # [m/s]
    battery: float              # [%]
    waypoints: np.ndarray       # (n, 3)
    index: int                  # waypoint the drone is flying to
    lap: int
    trail: np.ndarray           # (k, 3), oldest first
    image: np.ndarray | None = None   # onboard camera, (h, w, 3) uint8
    image_id: int = 0                 # changes whenever `image` does


def make_frame(mission, trail, image=None, image_id=0):
    """Build an OverlayFrame from a studio_mission.Mission (copies everything)."""
    s = mission.status()
    return OverlayFrame(t=s["t"], pos=s["pos"].copy(), yaw=s["yaw"], speed=s["speed"],
                        battery=s["battery"], waypoints=mission.waypoints.copy(), index=s["index"],
                        lap=s["lap"], trail=trail.points(), image=image, image_id=image_id)


class SharedSlot:
    """The sim thread put()s a new frame, the viewer thread get()s the newest one."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None

    def put(self, frame):
        with self._lock:
            self._frame = frame

    def get(self):
        with self._lock:
            return self._frame


class Trail:
    """The last `max_points` positions, at least `spacing` metres apart."""

    def __init__(self, max_points=150, spacing=0.1):
        self.max_points, self.spacing, self._pts = max_points, spacing, []

    def add(self, pos):
        if not self._pts or np.linalg.norm(pos - self._pts[-1]) >= self.spacing:
            self._pts = (self._pts + [np.array(pos, float)])[-self.max_points:]

    def points(self):
        return np.array(self._pts).reshape(-1, 3)


def sphere(pos, radius, rgba):
    g = mujoco.MjvGeom()
    mujoco.mjv_initGeom(g, int(mujoco.mjtGeom.mjGEOM_SPHERE), np.full(3, radius),
                        np.asarray(pos, float), np.eye(3).ravel(), rgba)
    return g


def segment(a, b, width, rgba):
    g = mujoco.MjvGeom()
    mujoco.mjv_initGeom(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), np.zeros(3), np.zeros(3),
                        np.eye(3).ravel(), rgba)
    mujoco.mjv_connector(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), width,
                         np.asarray(a, float), np.asarray(b, float))
    return g


def marker_geoms(frame):
    """Waypoints (grey, the current one magenta), a line to it, and the trail (cyan)."""
    geoms = [sphere(p, 0.12 if i == frame.index else 0.06, MAGENTA if i == frame.index else GREY)
             for i, p in enumerate(frame.waypoints)]
    geoms.append(segment(frame.pos, frame.waypoints[frame.index], 0.006, MAGENTA))
    geoms += [segment(a, b, 0.012, CYAN) for a, b in zip(frame.trail[:-1], frame.trail[1:])]
    return geoms


def copy_to_scene(geoms, scn):
    """Copy MjvGeoms into an MjvScene such as the classic viewer's user_scn."""
    scn.ngeom = 0
    for g in geoms[:scn.maxgeom]:
        dst = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(dst, g.type, g.size, g.pos, g.mat.ravel(), g.rgba)
        dst.size[:] = g.size      # initGeom reads a capsule size as (radius, half-length)
        scn.ngeom += 1


def camera_pose(cam):
    """The numbers a user changes when moving an MjvCamera with the mouse."""
    return (cam.azimuth, cam.elevation, cam.distance, *cam.lookat)


class FollowCamera:
    """Chase camera: looks at the drone from behind and above, smoothed over frames."""

    def __init__(self, distance=4.0, elevation=-20.0, smooth=0.1, turn=0.04):
        self.distance, self.elevation, self.smooth, self.turn = distance, elevation, smooth, turn
        self._started = False

    def update(self, cam, pos, yaw):
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
        if not self._started:                           # first frame: jump straight there
            cam.lookat[:], cam.azimuth, self._started = pos, np.degrees(yaw), True
        cam.lookat[:] = (1 - self.smooth) * cam.lookat + self.smooth * np.asarray(pos)
        turn = (np.degrees(yaw) - cam.azimuth + 180.0) % 360.0 - 180.0    # shortest way round
        cam.azimuth += self.turn * turn
        cam.distance, cam.elevation = self.distance, self.elevation


def status_rows(frame):
    """(label, value) pairs for a status panel."""
    wp = frame.waypoints[frame.index]
    return [("altitude", f"{frame.pos[2]:.2f} m"),
            ("speed", f"{frame.speed:.2f} m/s"),
            ("battery", f"{frame.battery:.0f} %"),
            ("waypoint", f"{frame.index} -> ({wp[0]:.0f}, {wp[1]:.0f}, {wp[2]:.1f})"),
            ("lap", f"{frame.lap + 1}"),
            ("sim time", f"{frame.t:.1f} s")]


if __name__ == "__main__":                 # self-test: no window, just the data path
    import studio_mission as sm

    model, data = sm.load_quadrotor()
    mission, trail, slot = sm.Mission(model, data), Trail(), SharedSlot()

    def sim_thread():
        for _ in range(300):                  # 5 s of flight in 1/60 s frames
            mission.advance(1 / 60)
            trail.add(data.qpos[:3])
            slot.put(make_frame(mission, trail))

    worker = threading.Thread(target=sim_thread)
    worker.start()
    worker.join()
    frame = slot.get()
    geoms = marker_geoms(frame)
    print(f"frame at t = {frame.t:.2f} s, trail {len(frame.trail)} points, {len(geoms)} marker geoms")
    scn = mujoco.MjvScene(model, maxgeom=500)
    copy_to_scene(geoms, scn)
    print("copied into an MjvScene:", scn.ngeom, "geoms")
    cam, follow = mujoco.MjvCamera(), FollowCamera()
    for _ in range(120):
        follow.update(cam, frame.pos, frame.yaw)
    print("camera looks at", cam.lookat.round(2), "drone at", frame.pos.round(2),
          f"azimuth {cam.azimuth:.0f} deg, drone yaw {np.degrees(frame.yaw):.0f} deg")
    for label, value in status_rows(frame):
        print(f"  {label:9s} {value}")
