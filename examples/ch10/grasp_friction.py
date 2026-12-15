"""A slippery cube: why setting its friction alone does nothing, and how priority fixes that."""
from grasp_lab import CLOSED, OPEN, make_scene, move_ee

for friction, priority in [(1.0, 0), (0.2, 0), (0.2, 1)]:
    model, data = make_scene(mass=0.1, friction=friction, priority=priority)
    move_ee(model, data, [0.5, 0, 0.15], OPEN)
    move_ee(model, data, [0.5, 0, 0.02], OPEN)
    move_ee(model, data, [0.5, 0, 0.02], CLOSED, duration=0.2, settle=0.8)
    move_ee(model, data, [0.5, 0, 0.25], CLOSED)
    z = data.body("object").xpos[2]
    used = data.contact[0].friction[0] if data.ncon else float("nan")
    print(f"cube friction {friction}, priority {priority}: cube z = {z:.3f} m "
          f"({'lifted' if z > 0.15 else 'SLIPPED'}); a contact's friction = {used:.2f}")
