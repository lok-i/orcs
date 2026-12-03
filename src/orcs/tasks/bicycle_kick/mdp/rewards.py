"""Reward terms — the bicycle-kick task signal.

Start simple: tracking (the flip and its landing) is mjlab's, and the one ACTIVE
task term is the sparse goal. No reference ball: before contact the ball is
ballistic (nothing to track), and after it any reference would be a designed path
into the net — exactly what the policy is here to find. The frozen base already
scores ~17 % for free at 4 m, so the sparse signal is live from iteration zero.

Two shaping terms ship wired at weight 0 (mjlab skips them; the critic's reward
vector reads 0): switch one on only with a theory for why a run needs it.

  goal_scored           once, as the ball is wholly behind the line, in the net   ACTIVE
  leg_ball_proximity    before contact, near arrival: a leg closing on the ball   weight 0
  ball_aim              once, as the ball leaves the leg: where its free flight   weight 0
                        crosses the goal mouth (0 m inside -> 1)

Event terms return 1/dt on their step, so `weight` is the per-event magnitude
(the manager multiplies by dt).
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv

__all__ = ["ball_aim", "goal_scored", "leg_ball_proximity"]


def goal_scored(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """1 on the step the ball is wholly behind the line, inside the net."""
    cmd = env.command_manager.get_term(command_name)
    return cmd.score_now.float() / env.step_dt


def leg_ball_proximity(
    env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.3,
    reach: float = 0.16, window_s: float = 0.3,
) -> torch.Tensor:
    """exp(-max(d - reach, 0)^2 / std^2), d = ball centre to the nearer knee->ankle
    segment (reach ~ ball + shin radii); live only while served, untouched and
    within `window_s` of the arrival."""
    cmd = env.command_manager.get_term(command_name)
    seg = cmd.robot.data.body_link_pos_w[:, cmd._legs]  # (B, 2 sides, knee/ankle, 3)
    a, b, p = seg[:, :, 0], seg[:, :, 1], cmd.ball.data.root_link_pos_w[:, None]
    ab = b - a
    t = (((p - a) * ab).sum(-1) / ab.square().sum(-1).clamp(min=1e-6)).clamp(0.0, 1.0)
    d = torch.linalg.vector_norm(p - (a + t[..., None] * ab), dim=-1).min(-1).values
    live = cmd.served & ~cmd.touched & (cmd.time_to_arrival().abs() < window_s)
    return torch.exp(-((d - reach).clamp(min=0.0) / std).square()) * live.float()


def ball_aim(env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 1.0) -> torch.Tensor:
    """exp(-miss^2 / std^2) on the release step (`BicycleKickCommand.aim_miss`).
    Known flat spot: a ball not heading for the goal plane logs miss = 5 m -> ~0."""
    cmd = env.command_manager.get_term(command_name)
    return torch.exp(-(cmd.aim_miss / std).square()) * cmd.release_now.float() / env.step_dt
