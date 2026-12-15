"""Chapter 14 quiz solution: command joints by NAME (like a ROS JointState-style command)."""
from pathlib import Path

import numpy as np

from bridge_core import ArmSim


class NamedArmSim(ArmSim):
    def set_ctrl_by_name(self, names, values):
        """Set only the named actuators; leave the others at their current command."""
        if len(names) != len(values):
            raise ValueError("names and values must have the same length")
        ctrl = self.data.ctrl.copy()
        for name, value in zip(names, values):
            ctrl[self.actuator_names.index(name)] = value   # ValueError for unknown names
        self.set_ctrl(ctrl)


sim = NamedArmSim(Path(__file__).resolve().parent / "two_link_arm.xml")
sim.set_ctrl_by_name(["elbow"], [-1.0])          # only the elbow
sim.advance(1.0)
print("ctrl after elbow-only command:", sim.data.ctrl)
sim.set_ctrl_by_name(["elbow", "shoulder"], [0.5, 9.0])   # order free; 9.0 gets clipped
print("ctrl after reordered command :", sim.data.ctrl)
sim.advance(1.0)
print("positions:", np.round(sim.joint_state()["position"], 3))
try:
    sim.set_ctrl_by_name(["wrist"], [0.0])
except ValueError as e:
    print("ValueError:", e)
