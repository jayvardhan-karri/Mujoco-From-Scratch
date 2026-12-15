import numpy as np

# Creating arrays
a = np.array([1.0, 2.0, 3.0])            # from a list
z = np.zeros(4)                          # four zeros (float64)
r = np.arange(0, 1, 0.25)                # like range(), but floats allowed
t = np.linspace(0, 1, 5)                 # 5 evenly spaced values from 0 to 1, inclusive
m = np.array([[1, 2, 3],
              [4, 5, 6]])                # a 2D array: 2 rows, 3 columns
print(a, z, r, t, sep="\n")
print("m.shape =", m.shape, " m.ndim =", m.ndim, " m.size =", m.size, " m.dtype =", m.dtype)
print("a.dtype =", a.dtype)

# Indexing and slicing (same rules as lists, plus one index per dimension)
print(a[0], a[-1], a[0:2])               # first, last, first two
print(m[1, 2], m[0], m[:, 1])            # row 1 col 2, row 0, column 1
print(m[:, 1:])                          # all rows, columns 1 and 2

# Elementwise maths: no loops needed
print(a * 2, a + a, a**2, np.sqrt(a))

# Reductions
print(a.sum(), a.mean(), a.max(), a.argmax(), m.sum(axis=0))

# Boolean masks
heights = np.array([0.5, -0.2, 0.1, -0.7])
below = heights < 0
print(below, heights[below], np.count_nonzero(below))

# Reshape: same numbers, different shape
print(np.arange(6).reshape(2, 3))
