"""Thrown-ball entity — a free-flying sphere.

A primitive, not a mesh from the `assets` dep: a ball is fully specified by a
radius and a mass, so generating the spec is exact and a roster of ball sizes
costs nothing. That is the whole difference from `objects.py`, whose variants
exist because a suitcase cannot be written down.

Defaults are a basketball (r 0.12 m, 0.62 kg). Size is what sets both the visual
angular size at range and the collision cross-section, so it is the one knob a
perception experiment varies.

`SOCCER_BALL` is a FIFA size 5 whose bounce is calibrated at the tasks' 5 ms step:
a contact must span >= 3 steps to integrate stably, so the ball is soft by
construction (COR 0.76 at 3-6 m/s, 0.58 at 10 m/s; sinks 1.6-4.2 cm, as a real
one deforms). `priority=1` makes its contact parameters win every pairing, so
floor and foot alike see the calibrated ball. Its look is dm_control's soccer
ball: a 6-face cube texture on the sphere (`textures/soccer_ball`, Apache-2.0).
"""

from __future__ import annotations

from importlib.resources import files
from typing import Callable

import mujoco
from mjlab.entity import EntityCfg

__all__ = ["BALL_BODY_NAME", "BALL_GEOM_NAME", "SOCCER_BALL", "ball_entity_cfg"]

BALL_BODY_NAME = "ball"
BALL_GEOM_NAME = "ball_collision"

_XML = """
<mujoco model="ball">
  <asset>{texture}
    <material name="ball_mat" rgba="{r} {g} {b} 1" specular="0.3" shininess="0.4"{mat_tex}/>
  </asset>
  <worldbody>
    <body name="{body}" pos="0 0 {spawn_z}">
      <freejoint/>
      <geom name="{geom}" type="sphere" size="{radius}" mass="{mass}"
            material="ball_mat" friction="0.6 0.005 0.0001"
            solref="{solref}" solimp="0.9 0.95 0.001" priority="{priority}"/>
    </body>
  </worldbody>
</mujoco>
"""


SOCCER_BALL = dict(radius=0.11, mass=0.43, rgb=(1.0, 1.0, 1.0), solref=(0.04, 0.15), priority=1,
                   texture="soccer_ball")
"""FIFA size 5, bounce-calibrated (module docstring): `ball_entity_cfg(**SOCCER_BALL)`."""


def _cube_texture(name: str) -> str:
    """`<texture type="cube">` over the six faces shipped in `orcs/assets/textures/<name>/`."""
    d = files("orcs.assets") / "textures" / name
    faces = " ".join(f'file{f}="{d / (f + ".png")}"' for f in ("up", "down", "front", "back", "left", "right"))
    return f'\n    <texture name="ball_tex" type="cube" {faces}/>'


def _spec_fn(xml: str) -> Callable[[], mujoco.MjSpec]:
    return lambda: mujoco.MjSpec.from_string(xml)


def ball_entity_cfg(
    radius: float = 0.12,
    mass: float = 0.62,
    rgb: tuple[float, float, float] = (0.85, 0.25, 0.12),
    spawn_z: float = 5.0,
    solref: tuple[float, float] = (0.01, 1.0),
    priority: int = 0,
    texture: str | None = None,
) -> EntityCfg:
    """One sphere with a freejoint, parked out of the way until thrown.

    `spawn_z` is where the ball sits between throws — high enough to be out of
    the head camera's frame and out of contact, so a parked ball is not a
    standing distractor. The throw event teleports it to the launch point; it
    never needs to be "spawned".
    """
    xml = _XML.format(
        body=BALL_BODY_NAME, geom=BALL_GEOM_NAME, radius=radius, mass=mass,
        r=rgb[0], g=rgb[1], b=rgb[2], spawn_z=spawn_z,
        solref=f"{solref[0]:g} {solref[1]:g}", priority=priority,
        texture=_cube_texture(texture) if texture else "", mat_tex=' texture="ball_tex"' if texture else "",
    )
    return EntityCfg(
        spec_fn=_spec_fn(xml),
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, spawn_z)),
    )
