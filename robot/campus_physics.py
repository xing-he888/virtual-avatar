"""Static campus collision layer. Map X points east, Z south, units are metres."""
import json
import math
from pathlib import Path
from xml.etree.ElementTree import SubElement

import mujoco as mj

ORIGIN = (310., 412.)
SCENE = Path(__file__).parent / "campus" / "physics.json"


def to_physics(x, z):
    return ORIGIN[0] - x, z - ORIGIN[1]


def to_map(x, y):
    return ORIGIN[0] - x, ORIGIN[1] + y


def reset_pose(model, data, x, z, yaw=0.):
    mj.mj_resetData(model, data)
    data.qpos[:2] = to_physics(x, z)
    data.qpos[3:7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
    mj.mj_forward(model, data)


def add_campus(world, body):
    scene = json.loads(SCENE.read_text(encoding="utf8"))
    # Separate masks keep the enlarged display footprint off the wheel/ground layer.
    SubElement(body, "geom", name="bumper", type="box", pos="0 0 .26",
               size=".59 .45 .18", mass="0", contype="2", conaffinity="4",
               rgba="0 0 0 0")

    def obstacle(name, x, z, kind, size, yaw=0.):
        px, py = to_physics(x, z)
        SubElement(world, "geom", name=name, pos=f"{px} {py} 1",
                   type=kind, size=size, euler=f"0 0 {math.degrees(yaw)}",
                   contype="4", conaffinity="2", friction=".35 .001 .001",
                   solref=".008 1")

    width = scene["width"]
    limits = [(2, 2, 3, 481), (width-3, 2, width-2, 481),
              (3, 2, width-3, 3), (3, 480, width-3, 481)]
    for i, (a, b, c, d) in enumerate(scene["boxes"] + limits):
        obstacle(f"wall_{i}", (a+c)/2, (b+d)/2, "box", f"{(c-a)/2} {(d-b)/2} 1")
    for group in ("trees", "lamps"):
        for i, (x, z, radius) in enumerate(scene[group]):
            obstacle(f"{group}_{i}", x, z, "cylinder", f"{radius} 1")
    obstacle("flag", 324, 350, "cylinder", "1.65 1")
    hall = scene["hall"]
    r = hall["radius"] + .82
    obstacle("hall", hall["x"], hall["z"], "ellipsoid",
             f"{r} {r * hall['depth'] / hall['radius']} 4", hall["yaw"])


def blocked(data, bumper, mode):
    """Only cancel commands driving into contact, so reversing remains possible."""
    if mode not in ("forward", "back"):
        return False
    direction = data.geom_xmat[bumper].reshape(3, 3)[:, 1]
    if mode == "forward":
        direction = -direction
    for contact in data.contact:
        first, second = contact.geom
        if bumper in (first, second):
            sign = 1 if first == bumper else -1
            if sign * (contact.frame[:3] @ direction) > .05:
                return True
    return False
