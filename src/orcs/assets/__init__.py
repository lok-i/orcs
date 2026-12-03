"""Assets — robot and object entity configs, one module per asset family.

  g1        flat-hand Unitree G1 (SONIC WBC base robot)
  objects   omni-object variant entity (one object per world, round-robin)
  ball      thrown-ball sphere (generated, not a mesh — see its docstring)
  goal      soccer goal: posts + bar + box-collider net (generated)

Add a robot by dropping a sibling module and re-exporting its ``get_*_cfg``
below; asset trees resolve through :mod:`orcs.core.paths`, never hardcoded.
"""

from orcs.assets.ball import (
    BALL_BODY_NAME,
    BALL_GEOM_NAME,
    SOCCER_BALL,
    ball_entity_cfg,
)
from orcs.assets.g1 import (
    find_body,
    find_body_or_none,
    flat_hand_spec,
    get_g1_flat_hand_cfg,
)
from orcs.assets.goal import GOAL_BODY_NAME, GOAL_X07, goal_entity_cfg
from orcs.assets.objects import (
    OBJECT_BODY_NAME,
    Collision,
    object_spec,
    omni_object_entity_cfg,
)
from orcs.assets.uolm_scenes import (
    BIG_CUBE_HALF_EXTENT,
    BIG_CUBE_MASS,
    SMALL_CUBE_HALF_EXTENT,
    SMALL_CUBE_MASS,
    TABLE_CENTER_HEIGHT,
    TABLE_SIZE,
    WOODCHAIR2_MESH_SCALE,
    UolmReconstructedScene,
    reconstructed_object_entity_cfg,
    reconstructed_object_variants_entity_cfg,
    table_entity_cfg,
)

__all__ = [
    "BALL_BODY_NAME",
    "BALL_GEOM_NAME",
    "GOAL_BODY_NAME",
    "GOAL_X07",
    "SOCCER_BALL",
    "OBJECT_BODY_NAME",
    "Collision",
    "BIG_CUBE_HALF_EXTENT",
    "BIG_CUBE_MASS",
    "SMALL_CUBE_HALF_EXTENT",
    "SMALL_CUBE_MASS",
    "TABLE_CENTER_HEIGHT",
    "TABLE_SIZE",
    "UolmReconstructedScene",
    "WOODCHAIR2_MESH_SCALE",
    "ball_entity_cfg",
    "find_body",
    "goal_entity_cfg",
    "find_body_or_none",
    "flat_hand_spec",
    "get_g1_flat_hand_cfg",
    "object_spec",
    "omni_object_entity_cfg",
    "reconstructed_object_entity_cfg",
    "reconstructed_object_variants_entity_cfg",
    "table_entity_cfg",
]
