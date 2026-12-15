# How the error of Euler integration depends on the timestep.
def simulate(dt, duration=1.0, z0=10.0, g=-9.81):
    """Euler-integrate a falling ball and return its height after `duration` s."""
    z, v = z0, 0.0
    n_steps = round(duration / dt)
    for _ in range(n_steps):
        z = z + v * dt
        v = v + g * dt
    return z


exact = 10.0 + 0.5 * -9.81 * 1.0**2
print(f"exact height after 1 s: {exact:.5f} m")
for dt in [0.1, 0.01, 0.001, 0.0001]:
    z = simulate(dt)
    print(f"dt = {dt:<7} steps = {round(1 / dt):>5}   z = {z:.5f} m   error = {z - exact:+.5f} m")
