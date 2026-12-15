import numpy as np

a = np.array([3.0, 0.0, 4.0])
b = np.array([0.0, 2.0, 0.0])

print("a + b      =", a + b)
print("2 * a      =", 2 * a)
print("|a|        =", np.linalg.norm(a))            # length: sqrt(3^2 + 0^2 + 4^2) = 5
print("unit a     =", a / np.linalg.norm(a))        # same direction, length 1
print("a . b      =", np.dot(a, b))                 # 0 -> perpendicular
print("a @ b      =", a @ b)                        # same as np.dot for two vectors

# Angle between two vectors from the dot product: cos(angle) = a.b / (|a| |b|)
u = np.array([1.0, 0.0, 0.0])
v = np.array([1.0, 1.0, 0.0])
cos_angle = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
print(f"angle(u,v) = {np.degrees(np.arccos(cos_angle)):.1f} deg")

# Cross product: perpendicular to both, follows the right-hand rule
x = np.array([1.0, 0.0, 0.0])
y = np.array([0.0, 1.0, 0.0])
print("x cross y  =", np.cross(x, y))               # = z

# Torque = r x F: a 10 N downward force, 0.5 m out along x from a hinge
r = np.array([0.5, 0.0, 0.0])
F = np.array([0.0, 0.0, -10.0])
print("torque     =", np.cross(r, F), "N m")        # 5 N m about +y
