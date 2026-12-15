# A ball falling from 10 m, simulated with Euler integration in plain Python.
g = -9.81          # gravity, m/s^2 (negative = downwards)
dt = 0.1           # timestep, s
z, v = 10.0, 0.0   # the state: height (m) and vertical velocity (m/s)
t = 0.0            # simulation time, s

for step in range(10):
    a = g              # 1. forces -> acceleration (here: only gravity)
    z = z + v * dt     # 2. move the position using the current velocity
    v = v + a * dt     # 3. change the velocity using the acceleration
    t = t + dt         # 4. advance the clock
    exact = 10.0 + 0.5 * g * t**2   # the textbook free-fall formula
    print(f"t = {t:.1f} s   z = {z:6.3f} m   exact = {exact:6.3f} m")
