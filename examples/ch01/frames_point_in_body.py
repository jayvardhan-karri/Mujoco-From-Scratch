# A point given in a body's frame, expressed in the world frame - and back again.
import numpy as np


def rot_z(angle):
    """Rotation matrix for a rotation of `angle` radians about the z axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]])


# The body (say, a robot base) sits at t in the world, turned 90 degrees to the left (about +z).
t = np.array([2.0, 1.0, 0.0])
R = rot_z(np.radians(90))

# A camera mounted 1 m in front of the body and 0.5 m up, in BODY coordinates.
p_body = np.array([1.0, 0.0, 0.5])

p_world = R @ p_body + t                      # body -> world
print("camera in world frame:", p_world.round(6))

p_back = R.T @ (p_world - t)                  # world -> body (R.T is the inverse of R)
print("back in body frame   :", p_back.round(6))

# The same with one 4x4 homogeneous transform
T = np.eye(4)
T[:3, :3] = R
T[:3, 3] = t
p_world_h = T @ np.append(p_body, 1.0)        # append a 1 -> [x, y, z, 1]
print("with 4x4 transform   :", p_world_h.round(6))
print("T =\n", T.round(6))
print("inverse transform    :", (np.linalg.inv(T) @ p_world_h).round(6))
