"""Lesson 17.5: what happens if you do not rebind  model, data = handle.sync(model, data).

No window needed: a web viewer that nobody connects to is enough to run a
ViewerHandle. SwapModel stands in for Studio's Reload button, a dropped file or
a plugin calling handle.set_model(): on the third sync it publishes a new model.
"""
import mujoco
from mujoco.studio import launch_web, messages, plugin, viewer_protocol

import studio_mission as sm

BALLS = """<mujoco><worldbody>
  <body pos="0 0 1"><freejoint/><geom size="0.1"/></body>
  <body pos="0 1 1"><freejoint/><geom size="0.1"/></body>
  <body pos="1 0 1"><freejoint/><geom size="0.1"/></body>
</worldbody></mujoco>"""


class SwapModel(plugin.SimPlugin):
    def __init__(self):
        self.calls = 0

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        self.calls += 1
        if self.calls == 3:
            self.handle.set_model(mujoco.MjModel.from_xml_string(BALLS))


def run(rebind):
    model, data = sm.load_quadrotor()
    config = viewer_protocol.ViewerConfig(gfx="web", private=True)
    with launch_web.launch(config, plugins=[SwapModel()]) as handle:
        for _ in range(6):
            if rebind:
                model, data = handle.sync(model, data)
            else:
                handle.sync(model, data)
            mujoco.mj_step(model, data)
        shown = handle.model
    print(f"rebind={rebind}: we step a model with {model.nbody} bodies, "
          f"the viewer shows one with {shown.nbody}, same object: {shown is model}")


run(rebind=False)
run(rebind=True)
