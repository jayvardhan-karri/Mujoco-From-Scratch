# Functions, loops, f-strings, and the three containers you'll use most.
def free_fall_height(z0, t, g=9.81):
    """Height of an object dropped from z0 after t seconds."""
    return z0 - 0.5 * g * t**2


# for loop over a range of integers
for i in range(4):
    t = i * 0.1
    print(f"t = {t:.1f} s  ->  z = {free_fall_height(1.0, t):.3f} m")

# while loop: repeat until a condition becomes false
t = 0.0
while free_fall_height(1.0, t) > 0.0:
    t += 0.01
print(f"hits the ground after about {t:.2f} s")

# f-string format specs
x = 3.14159265
print(f"[{x}] [{x:.2f}] [{x:8.3f}] [{x:<8.1f}] [{x:+.1e}] [{42:05d}] [{0.25:.0%}]")

# list: ordered, changeable
heights = [1.0, 0.95, 0.80]
heights.append(0.56)
print(heights, len(heights), heights[0], heights[-1])

# tuple: ordered, NOT changeable - good for fixed groups like (x, y, z)
position = (0.0, 0.0, 1.0)
x, y, z = position                      # "unpacking"
print(f"z = {z}")

# dict: look values up by key (a name)
masses = {"ball": 1.0, "box": 2.5}
masses["drone"] = 0.03
for name, mass in masses.items():
    print(f"{name:>6}: {mass} kg")
