"""dashboard_classic.py - lesson 17.9: the classic-viewer backend (mujoco.viewer).

The same overlay as the Studio backend, built from the classic viewer's tools:
user_scn for the markers, set_texts for the status panel, set_images for the
onboard camera, and both side panels hidden. F follow camera, H hide overlay.
Run it directly for a short flight:  python examples/ch17/dashboard_classic.py
"""
import mujoco
import mujoco.viewer
import numpy as np

import studio_overlay as so


def bar(fraction, width=12):
    filled = round(np.clip(fraction, 0, 1) * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


class ClassicDashboard:
    def __init__(self, model, data, title=""):
        self.title, self.frame = title, None
        self.follow, self.overlay, self.pose_set = True, True, None
        self.chase = so.FollowCamera()
        self.v = mujoco.viewer.launch_passive(model, data, key_callback=self.key,
                                              show_left_ui=False, show_right_ui=False)

    def key(self, keycode):                    # called on the viewer thread; the viewer also
        if keycode == ord("F"):                # uses F (contact forces) and H (convex hulls)
            self.follow = not self.follow      # itself, which changes nothing for this drone
        elif keycode == ord("H"):
            self.overlay = not self.overlay

    def alive(self):
        return self.v.is_running()

    def show(self, frame):
        self.frame = frame

    def sync(self, model, data):
        f = self.frame
        with self.v.lock():                    # the viewer thread reads cam and user_scn
            cam = self.v.cam
            if self.follow and self.pose_set is not None and so.camera_pose(cam) != self.pose_set:
                self.follow = False            # the user dragged the view
            if self.follow and f is not None:
                self.chase.update(cam, f.pos, f.yaw)
            self.pose_set = so.camera_pose(cam)
            markers = so.marker_geoms(f) if f is not None and self.overlay else []
            so.copy_to_scene(markers, self.v.user_scn)
        if f is not None and self.overlay:
            self.overlays(f)
        else:
            self.v.clear_texts()
            self.v.clear_images()
        self.v.sync()
        return model, data                     # the classic viewer never swaps them

    def overlays(self, f):
        rows = [("battery", f"{bar(f.battery / 100)} {f.battery:.0f} %"),
                ("mission", bar(f.index / len(f.waypoints)))] + so.status_rows(f)
        rows.append(("keys", f"F follow camera ({'on' if self.follow else 'off'})  H hide"))
        labels, values = "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)
        self.v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                          f"{self.title}\n{labels}", f"\n{values}"))
        vp = self.v.viewport
        if f.image is not None and vp is not None and vp.width > 2 * f.image.shape[1]:
            h, w = f.image.shape[:2]                 # MjrRect: left, bottom, width, height
            rect = mujoco.MjrRect(vp.width - w - 10, vp.height - h - 10, w, h)
            self.v.set_images((rect, f.image))

    def close(self):
        self.v.close()


if __name__ == "__main__":
    import dashboard
    dashboard.main(["--viewer", "classic", "--seconds", "20"])
