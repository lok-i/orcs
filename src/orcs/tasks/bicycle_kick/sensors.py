"""Sensor configs — which leg met the ball, and what ends an episode.

The ground kill-switch is core's (`ground_contact_sensor`); this task names the bodies.
"""

from __future__ import annotations

from mjlab.sensor import ContactSensorCfg
from mjlab.sensor.contact_sensor import ContactMatch

from orcs.assets import BALL_BODY_NAME
from orcs.core.sensors import (  # noqa: F401 — this task's public sensor surface
    GROUND_CONTACT_SENSOR_NAME,
    LOCOMANIP_KILL_BODIES,
    ground_contact_sensor,
)

__all__ = [
    "GROUND_CONTACT_SENSOR_NAME", "FALL_BODIES", "LEG_BALL_SENSOR_NAME", "LEG_LINKS",
    "ground_contact_sensor", "leg_ball_sensor",
]

LEG_BALL_SENSOR_NAME = "leg_ball_contact"

FALL_BODIES = (*LOCOMANIP_KILL_BODIES, "head_collision")
"""A FALL: pelvis, torso, shoulders or head down. Hands may touch — a flip that
saves its landing on a palm still landed."""


LEG_LINKS = tuple(f"{k}_{b}_link" for k in ("left", "right") for b in ("hip_roll", "hip_yaw", "knee", "ankle_roll"))
"""Every leg link that carries a collision geom (hip, thigh, shin, foot), both sides."""


def leg_ball_sensor() -> ContactSensorCfg:
    """Ball contact on any leg link: `found` is (B, links); `primary_names` says which side."""
    return ContactSensorCfg(
        name=LEG_BALL_SENSOR_NAME,
        primary=ContactMatch(mode="body", pattern=LEG_LINKS, entity="robot"),
        secondary=ContactMatch(mode="body", pattern=BALL_BODY_NAME, entity=BALL_BODY_NAME),
        fields=("found",),
    )
