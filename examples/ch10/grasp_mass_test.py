"""Grasp a 4 cm cube, lift it, and find out how heavy it can be before it slips."""
import numpy as np

from grasp_lab import CLOSED, OPEN, finger_forces, is_grasped, make_scene, move_ee

for kp in [100, 1000]:                                    # Menagerie default, then 10x stiffer
    print(f"--- gripper kp = {kp} N/m")
    for mass in [0.1, 0.2, 0.5, 1.0, 2.0]:
        model, data = make_scene(mass=mass, gripper_kp=None if kp == 100 else kp)
        move_ee(model, data, [0.5, 0, 0.15], OPEN)        # above the cube
        move_ee(model, data, [0.5, 0, 0.02], OPEN)        # fingers around it
        move_ee(model, data, [0.5, 0, 0.02], CLOSED, duration=0.2, settle=0.8)   # squeeze
        f = finger_forces(model, data)
        squeeze = (f["left_finger"] + f["right_finger"]) / 2
        max_mass = 1.0 * 2 * squeeze / 9.81              # friction mu = 1, two contacts
        move_ee(model, data, [0.5, 0, 0.25], CLOSED)      # lift 23 cm
        lifted = data.body("object").xpos[2] > 0.15
        print(f"mass {mass:3.1f} kg: squeeze {squeeze:5.2f} N/finger -> mu*2N/g = "
              f"{max_mass:4.2f} kg; lifted: {lifted}, still grasped: {is_grasped(model, data)}")
