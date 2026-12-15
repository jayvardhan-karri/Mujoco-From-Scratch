import numpy as np

# Positions of 4 bodies, one (x, y, z) row each: shape (4, 3)
positions = np.array([[0.0, 0.0, 1.0],
                      [1.0, 0.0, 0.5],
                      [0.0, 2.0, 0.2],
                      [3.0, 4.0, 0.0]])
target = np.array([0.0, 0.0, 0.0])                    # shape (3,)

offsets = positions - target                          # (4,3) - (3,) -> each row minus target
distances = np.linalg.norm(offsets, axis=1)           # one length per row -> shape (4,)
print("distances:", distances)

shifted = positions + np.array([10.0, 0.0, 0.0])      # move every body 10 m along x
print("shifted x:", shifted[:, 0])

scales = np.array([[1.0], [2.0], [3.0], [4.0]])       # shape (4,1): one number per row
print("row-scaled:\n", positions * scales)

closest = np.argmin(distances)
print(f"closest body: index {closest}, at {positions[closest]}")

try:
    positions + np.array([1.0, 2.0])                  # (4,3) + (2,) -> incompatible
except ValueError as err:
    print("ValueError:", err)
