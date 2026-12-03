"""Soccer goal — posts + crossbar + a box-collider net, fixed per env.

Generated, not a mesh: a goal is a width, a height and a depth. Local frame: the
mouth is the plane x = 0 between the posts, +x points INTO the net, z up, origin
on the ground at the mouth centre. Fixed-base, so mjlab wraps it as mocap and
`reset_scene_to_default` places it at `init_state` + env origin, per env.

Colliders: posts/bar are capsules (the ball can ring off them); the net is four
thin boxes with `priority=2` and a critically damped `solref`, so they win the
pairing over the bouncy ball and a shot dies in the net instead of rebounding
out. The visual net (translucent panels + a coarse line mesh) never collides.
"""

from __future__ import annotations

from typing import Callable

import mujoco
from mjlab.entity import EntityCfg

__all__ = ["GOAL_BODY_NAME", "GOAL_X07", "goal_entity_cfg"]

GOAL_BODY_NAME = "goal"

GOAL_X07 = dict(width=7.32 * 0.7, height=2.44 * 0.7, depth=1.4, post_radius=0.06 * 0.7)
"""Regulation goal scaled x0.7 to the G1 (the human->G1 retarget scale)."""

_NET = dict(contype=1, conaffinity=1, priority=2, solref=[0.02, 1.0], friction=[1.0, 0.005, 0.0001])
_VIS = dict(contype=0, conaffinity=0, group=2)


def _spec_fn(width: float, height: float, depth: float, post_radius: float,
             mesh: float) -> Callable[[], mujoco.MjSpec]:
    def build() -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name=GOAL_BODY_NAME)
        w, h, d, t = width / 2, height, depth, 0.02
        cap = mujoco.mjtGeom.mjGEOM_CAPSULE
        box = mujoco.mjtGeom.mjGEOM_BOX
        white = [1, 1, 1, 1]
        for name, a, b in (("post_l", (0, w, 0), (0, w, h)), ("post_r", (0, -w, 0), (0, -w, h)),
                           ("bar", (0, -w, h), (0, w, h))):
            body.add_geom(name=f"{name}_collision", type=cap, fromto=[*a, *b], size=[post_radius, 0, 0], rgba=white)
        for name, pos, size in (("back", (d, 0, h / 2), (t, w, h / 2)), ("side_l", (d / 2, w, h / 2), (d / 2, t, h / 2)),
                                ("side_r", (d / 2, -w, h / 2), (d / 2, t, h / 2)), ("roof", (d / 2, 0, h), (d / 2, w, t))):
            body.add_geom(name=f"net_{name}_collision", type=box, pos=list(pos), size=list(size), group=3,
                          rgba=[1, 1, 1, 0], **_NET)
            body.add_geom(name=f"net_{name}_visual", type=box, pos=list(pos), size=list(size), rgba=[1, 1, 1, 0.12], **_VIS)
        line = dict(type=cap, size=[0.006, 0, 0], rgba=[1, 1, 1, 0.6], **_VIS)
        n_w, n_h, n_d = (max(int(round(x / mesh)), 1) for x in (width, height, depth))
        for i in range(n_w + 1):  # back + roof, along the width
            y = -w + i * width / n_w
            body.add_geom(fromto=[d, y, 0, d, y, h], **line)
            body.add_geom(fromto=[0, y, h, d, y, h], **line)
        for k in range(1, n_h + 1):  # back + sides, along the height
            z = k * height / n_h
            body.add_geom(fromto=[d, -w, z, d, w, z], **line)
            for s in (w, -w):
                body.add_geom(fromto=[0, s, z, d, s, z], **line)
        for j in range(1, n_d):  # sides + roof, along the depth
            x = j * depth / n_d
            for s in (w, -w):
                body.add_geom(fromto=[x, s, 0, x, s, h], **line)
            body.add_geom(fromto=[x, -w, h, x, w, h], **line)
        return spec
    return build


def goal_entity_cfg(
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw: float = 0.0,
    width: float = GOAL_X07["width"],
    height: float = GOAL_X07["height"],
    depth: float = GOAL_X07["depth"],
    post_radius: float = GOAL_X07["post_radius"],
    mesh: float = 0.35,
) -> EntityCfg:
    """A goal whose mouth centre sits at `pos` (env frame), net extending along yaw's +x."""
    import math
    rot = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    return EntityCfg(spec_fn=_spec_fn(width, height, depth, post_radius, mesh),
                     init_state=EntityCfg.InitialStateCfg(pos=pos, rot=rot))
