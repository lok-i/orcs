"""observation_cfgs.py — THE bicycle-kick signal library.

    [base]      policy + tokenizer streams   — mocke (frozen-base contract)
    [adapter]   AUGMENTATION                 — bicycle_kick: BALL kinematics + GOAL position
    [critic]    privileged full state        — + the serve's latches

Augmentation is 24-d (ball 6, goal 3, root state 9, twist cmd 6). Keep the
adapter rank below it, or adapter 0 silently goes full-rank at scale alpha.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import ModuleType

from mjlab.managers.observation_manager import ObservationGroupCfg

from orcs.assets import BALL_BODY_NAME, GOAL_BODY_NAME
from orcs.core.obs import T as _T
from orcs.core.obs import grp as _grp
from orcs.core.obs import (
    proprio_terms,
    robot_root_state_terms,
    robot_root_twist_cmd_terms,
)
from orcs.tasks.bicycle_kick import mdp

__all__ = ["ObsCtx", "base_obs", "scene_terms"]


@dataclass(frozen=True)
class ObsCtx:
    p: dict = field(default_factory=lambda: {"command_name": "motion"})


def scene_terms() -> dict:
    """THE exteroception: ball position + closing velocity, and where the goal is. Yaw frame."""
    return {
        "ball_pos_b": _T(mdp.entity_pos_b, {"entity_name": BALL_BODY_NAME}),
        "ball_vel_b": _T(mdp.entity_vel_b, {"entity_name": BALL_BODY_NAME}),
        "goal_pos_b": _T(mdp.entity_pos_b, {"entity_name": GOAL_BODY_NAME}),
    }


def augmentation_group(c: ObsCtx) -> ObservationGroupCfg:
    return _grp({**scene_terms(), **robot_root_state_terms(), **robot_root_twist_cmd_terms(c.p)})


def critic_group(c: ObsCtx) -> ObservationGroupCfg:
    return _grp({
        "command": _T(mdp.generated_commands, c.p),
        "motion_anchor_pos_b": _T(mdp.motion_anchor_pos_b_future, c.p),
        "motion_anchor_ori_b": _T(mdp.motion_anchor_ori_b_future, c.p),
        **proprio_terms(),
        "base_lin_vel": _T(mdp.base_lin_vel),
        **robot_root_state_terms(),
        "actions": _T(mdp.last_action),
        **scene_terms(),
        "strike_phase": _T(mdp.strike_phase, c.p),
        **robot_root_twist_cmd_terms(c.p),
        "reward_vec": _T(mdp.unweighted_reward_vector, {"enabled": True}),
    })


def base_obs(c: ObsCtx, profile: ModuleType) -> dict[str, ObservationGroupCfg]:
    """3-stream (frozen base): `profile`'s policy + tokenizer / augmentation / critic."""
    return {
        "policy": _grp(profile.policy_obs_terms()),
        **profile.extra_obs_groups(c.p["command_name"], mode="g1"),
        "augmentation": augmentation_group(c),
        "critic": critic_group(c),
    }
