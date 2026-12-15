# Chapter 0 quiz: a ball thrown straight up at 5 m/s, Euler-integrated in plain Python.
g, dt = -9.81, 0.001
z, v, t = 0.0, 5.0, 0.0
max_z = z

while z >= 0.0:            # until it comes back down to the ground
    z = z + v * dt
    v = v + g * dt
    t = t + dt
    max_z = max(max_z, z)

print(f"max height  : {max_z:.4f} m   (formula v0^2 / 2g = {5.0**2 / (2 * 9.81):.4f} m)")
print(f"time in air : {t:.3f} s    (formula 2 v0 / g   = {2 * 5.0 / 9.81:.3f} s)")
