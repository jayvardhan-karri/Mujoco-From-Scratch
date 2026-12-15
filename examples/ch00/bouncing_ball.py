# A ball dropped from 1 m onto a floor, with a very simple contact rule.
# Prints an ASCII "plot": one row per 0.05 s, the 'o' shows the height.
g, dt = -9.81, 0.001     # small timestep: contact needs it
z, v = 1.0, 0.0          # height of the ball's bottom (m), velocity (m/s)
restitution = 0.7        # fraction of speed kept after a bounce

for step in range(2001):             # 2 seconds
    if step % 50 == 0:               # print every 50 steps = 0.05 s
        t = step * dt
        column = round(z * 40)       # 40 characters per metre
        print(f"{t:4.2f} s |" + " " * column + "o")
    v = v + g * dt                   # semi-implicit Euler: velocity first...
    z = z + v * dt                   # ...then position with the new velocity
    if z < 0.0:                      # contact! the ball went into the floor
        z = 0.0                      # push it back out
        v = -restitution * v         # reverse (and shrink) the velocity
