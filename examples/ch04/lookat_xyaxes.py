"""Compute the xyaxes string for a camera at `pos` that looks at `target`."""
import numpy as np


def lookat_xyaxes(pos, target, up=(0.0, 0.0, 1.0)):
    """Return (x_axis, y_axis) for a camera at pos looking at target.

    MuJoCo cameras look along their own -Z axis, with +X = right and +Y = up.
    """
    forward = np.asarray(target, float) - np.asarray(pos, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)        # x axis: perpendicular to forward and world-up
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)    # y axis: completes the right-handed frame
    return right, cam_up


pos, target = [2.5, -2.5, 1.5], [0.0, 0.0, 0.3]
x, y = lookat_xyaxes(pos, target)
xyaxes = " ".join(f"{round(v, 3) + 0.0:g}" for v in [*x, *y])
print(f'<camera name="my_cam" pos="{" ".join(map(str, pos))}" xyaxes="{xyaxes}"/>')
