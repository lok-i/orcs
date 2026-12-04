"""Observation terms — the bicycle kick's privileged extras (critic only).

Ball and goal positions are core's entity terms (`entity_{pos,vel}_b`), named in
`observation_cfgs`; what is here reads the serve's latches, which no sensor on a
robot could observe.
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv

__all__ = ["strike_phase"]


def strike_phase(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """(time to arrival [s], touched, released, scored). (B, 4)."""
    cmd = env.command_manager.get_term(command_name)
    return torch.stack([cmd.time_to_arrival(), cmd.touched.float(), cmd.released.float(), cmd.scored.float()], -1)
