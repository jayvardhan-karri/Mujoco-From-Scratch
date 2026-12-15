# Classes, objects, attributes and methods - just enough to read model.opt.timestep.
class Options:
    """Simulation settings (a tiny imitation of MuJoCo's MjOption)."""

    def __init__(self, timestep, gravity):
        self.timestep = timestep          # attributes: data stored on the object
        self.gravity = gravity


class Model:
    def __init__(self, name):
        self.name = name
        self.opt = Options(timestep=0.002, gravity=(0.0, 0.0, -9.81))   # an object inside an object

    def steps_per_second(self):           # a method: a function that belongs to the object
        return round(1.0 / self.opt.timestep)


model = Model("falling ball")             # create an object (an "instance") of the class
print(model.name)
print(model.opt.timestep)                 # attribute of an attribute
print(model.steps_per_second())           # call a method
model.opt.timestep = 0.001                # attributes can be changed
print(model.steps_per_second())
print(type(model), type(model.opt))
