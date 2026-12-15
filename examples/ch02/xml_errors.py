"""Feed MuJoCo some broken XML and print the error message for each (lesson 2.1)."""
import mujoco

BROKEN = {
    "tag never closed":     '<mujoco><worldbody><geom size="0.1"></worldbody></mujoco>',
    "end tag misspelled":   '<mujoco><worldbody><geom size="0.1"/></worldbod></mujoco>',
    "value without quotes": '<mujoco><worldbody><geom size=0.1/></worldbody></mujoco>',
    "attribute misspelled": '<mujoco><worldbody><geom sise="0.1"/></worldbody></mujoco>',
    "element misspelled":   '<mujoco><worldbody><goem size="0.1"/></worldbody></mujoco>',
    "capital letter":       '<mujoco><worldbody><Geom size="0.1"/></worldbody></mujoco>',
    "keyword capitalized":  '<mujoco><worldbody><geom type="Sphere" size="0.1"/></worldbody></mujoco>',
    "commas in a list":     '<mujoco><worldbody><geom size="0.1" pos="0, 0, 1"/></worldbody></mujoco>',
    "too few numbers":      '<mujoco><worldbody><geom size="0.1" pos="0 1"/></worldbody></mujoco>',
    "geom outside world":   '<mujoco><geom size="0.1"/></mujoco>',
}

for label, xml in BROKEN.items():
    try:
        mujoco.MjModel.from_xml_string(xml)
        print(f"--- {label}: loaded fine?!")
    except ValueError as err:           # MuJoCo reports bad XML as a ValueError
        print(f"--- {label}")
        print(str(err).strip())
