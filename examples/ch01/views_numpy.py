import numpy as np

a = np.array([10.0, 20.0, 30.0, 40.0])

# 1. Plain assignment: no copy at all, just a second name for the same array.
b = a
b[0] = -1.0
print("after b[0] = -1    a =", a, " (b is a:", b is a, ")")

# 2. A slice is a VIEW: a window onto the same memory.
s = a[1:3]
s[0] = 99.0
print("after s[0] = 99    a =", a, " shares memory:", np.shares_memory(a, s))

# 3. .copy() (or np.copy) makes an independent array.
c = a.copy()
c[0] = 123.0
print("after c[0] = 123   a =", a, " shares memory:", np.shares_memory(a, c))

# 4. Indexing with a list (or a boolean mask) gives a COPY, not a view.
f = a[[0, 1]]
f[0] = 555.0
print("after f[0] = 555   a =", a)

# 5. In-place maths changes the array; normal maths makes a new one.
v = a[0:2]
v += 1             # in place: modifies a
v = v * 10         # new array: the name v now points elsewhere, a is untouched
print("after v += 1; v = v * 10    a =", a, " v =", v)
