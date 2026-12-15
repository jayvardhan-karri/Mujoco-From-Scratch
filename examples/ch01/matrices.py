import numpy as np

A = np.array([[2.0, 0.0, 0.0],
              [0.0, 3.0, 0.0],
              [1.0, 0.0, 1.0]])
x = np.array([1.0, 2.0, 3.0])

print("A @ x =", A @ x)                  # matrix times vector
print("A.T =\n", A.T)                    # transpose: rows become columns
print("A @ A.T =\n", A @ A.T)            # matrix times matrix
print("A * A =\n", A * A)                # NOT matrix multiplication: elementwise!

I = np.eye(3)                            # identity matrix
print("A @ I == A:", np.allclose(A @ I, A))

# Solving A y = b for y. Prefer solve() over computing the inverse.
b = np.array([4.0, 9.0, 5.0])
y = np.linalg.solve(A, b)
print("solution y =", y, " check A @ y =", A @ y)
print("inverse  =\n", np.linalg.inv(A))
print("det(A)   =", np.linalg.det(A))
