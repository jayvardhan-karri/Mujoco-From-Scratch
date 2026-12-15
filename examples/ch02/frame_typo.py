"""A typo in a <frame> attribute is NOT reported. Compare with a <body>. (lesson 2.12)"""
import mujoco

for element in ["frame", "body"]:
    xml = f'<mujoco><worldbody><{element} poss="1 0 0"><geom size="0.1"/></{element}></worldbody></mujoco>'
    try:
        model = mujoco.MjModel.from_xml_string(xml)
        print(f"<{element} poss=...>: loaded, geom ended up at {model.geom_pos[0]}")
    except ValueError as err:
        print(f"<{element} poss=...>: {str(err).strip()}")
