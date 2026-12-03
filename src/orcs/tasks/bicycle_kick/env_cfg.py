"""BicycleKick env — frozen-WBC adapter over ONE flip reference, a ball served onto its strike.

    bicycle_kick_env_cfg(agent="sonic" | "supermimic", play=False, ...)

The reference is a BONES-SEED backflip (`orcs-make-bicycle-kick`) that the frozen base
already tracks and lands; near its overhead apex a served ball meets a leg. The
serve is online and only ever aims at a leg (`mdp.BicycleKickCommand`): contact
anywhere on it counts, and scoring is the policy's job, never the throw's.

Reward stack, simple on purpose: UOLM's tracking set at half weight (it keeps the
flip and its marginal landing) + ONE active task term, the sparse goal + orcs's
regularizer pair. No ball reference; two shaping terms wired at weight 0 (`mdp.rewards`).
Terminations: a fall and the clock; the ball never ends an episode.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.manipulation.mdp.terminations import illegal_contact
from mjlab.tasks.tracking.mdp import rewards as tracking_rewards
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from orcs.assets import (
    BALL_BODY_NAME,
    GOAL_BODY_NAME,
    GOAL_X07,
    SOCCER_BALL,
    ball_entity_cfg,
    get_g1_flat_hand_cfg,
    goal_entity_cfg,
)
from orcs.core.bases import BASES
from orcs.core.data.scan import scan_flat
from orcs.core.obs import apply_obs_noise
from orcs.core.paths import DATA_ROOT
from orcs.core.robustness import apply_robot_robustness, strip_domain
from orcs.tasks.bicycle_kick import mdp
from orcs.tasks.bicycle_kick.observation_cfgs import ObsCtx, base_obs
from orcs.tasks.bicycle_kick.sensors import (
    FALL_BODIES,
    GROUND_CONTACT_SENSOR_NAME,
    LEG_BALL_SENSOR_NAME,
    ground_contact_sensor,
    leg_ball_sensor,
)

__all__ = ["bicycle_kick_env_cfg", "bicycle_kick_root"]

_P = {"command_name": "motion"}
EPISODE_LENGTH_S = 5.0
"""From the earliest RSI (frame 0, standing) past the strike (~2.5 s) and the landing."""
REFERENCE = "flip_kick"


def bicycle_kick_root() -> str:
    return str(DATA_ROOT / "bicycle_kick_motions" / REFERENCE)


@lru_cache(maxsize=None)
def _resolve() -> tuple[str, str]:
    """(reference dir, its motion.npz) — raises (-> SKIP_REASON) with the fix if absent."""
    try:
        files = scan_flat(bicycle_kick_root())
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"{e} — build it with `orcs-make-bicycle-kick` (needs a local BONES-SEED copy; "
            "the reference is derived from it and is never redistributed)."
        ) from e
    return bicycle_kick_root(), files[0]


def _tracking(w: float) -> dict:
    """UOLM's tracking set, scaled by `w`."""
    t = tracking_rewards
    return {
        "root_pos": RewardTermCfg(func=t.motion_global_anchor_position_error_exp, weight=0.5 * w, params={**_P, "std": 0.3}),
        "root_ori": RewardTermCfg(func=t.motion_global_anchor_orientation_error_exp, weight=0.5 * w, params={**_P, "std": 0.4}),
        "body_pos": RewardTermCfg(func=t.motion_relative_body_position_error_exp, weight=1.0 * w, params={**_P, "std": 0.3}),
        "body_ori": RewardTermCfg(func=t.motion_relative_body_orientation_error_exp, weight=1.0 * w, params={**_P, "std": 0.4}),
        "body_lin_vel": RewardTermCfg(func=t.motion_global_body_linear_velocity_error_exp, weight=1.0 * w, params={**_P, "std": 1.0}),
        "body_ang_vel": RewardTermCfg(func=t.motion_global_body_angular_velocity_error_exp, weight=1.0 * w, params={**_P, "std": 3.14}),
    }


def bicycle_kick_env_cfg(
    *,
    agent: str = "sonic",
    play: bool = False,
    num_steps_per_env: int = 24,
    robot_cfg: Callable[[], EntityCfg] | None = None,
    goal_distance: float = 4.0,
    tracking_weight: float = 0.5,
) -> ManagerBasedRlEnvCfg:
    """Frozen base (`agent`, a `BASES` key) + LoRA: flip, meet the served ball, score.

    The goal sits `goal_distance` behind the robot's start (it faces +x, the flip
    travels -x), mouth toward the robot. 4 m (1024 frozen-base rollouts, nominal serve):
    17 % of balls go in for free and arrive 0.7 s after the strike — before the
    median post-strike fall (~1 s), so the fall termination costs no goal credit.
    At 7 m: 7 % in, 1.3 s, a fifth of them lost to falls. Serve knobs live on the
    command: `--env.commands.motion.serve.<field>`.
    """
    assert agent in BASES, f"unknown agent {agent!r}"
    profile = BASES[agent].profile
    motion_dir, motion_file = _resolve()
    goal = mdp.GoalCfg(pos=(-goal_distance, 0.0, 0.0), yaw=math.pi, width=GOAL_X07["width"],
                       height=GOAL_X07["height"], depth=GOAL_X07["depth"])

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={
                BALL_BODY_NAME: ball_entity_cfg(**SOCCER_BALL),
                GOAL_BODY_NAME: goal_entity_cfg(pos=goal.pos, yaw=goal.yaw),
            },
            num_envs=1,
            env_spacing=12.0,  # a goal + net 4-5.4 m behind each robot; neighbours stay apart on screen
        ),
        observations={},
        actions={},
        commands={},
        events={
            "reset_default": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset"),
            "policy_update_counter": EventTermCfg(
                func=mdp.PolicyUpdateCounter, mode="interval", interval_range_s=(0.0, 0.0),
                is_global_time=True, params={"num_steps_per_env": num_steps_per_env}),
        },
        rewards={},
        terminations={},
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD, distance=7.0, elevation=-12.0, azimuth=110.0),
        sim=SimulationCfg(nconmax=150, njmax=400, mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20)),
        decimation=4,
        episode_length_s=EPISODE_LENGTH_S,
    )

    robot = profile.robot_cfg(base=(robot_cfg or get_g1_flat_hand_cfg)())
    cfg.scene.entities["robot"] = robot
    cfg.actions["joint_pos"] = profile.action_cfg(robot)
    cfg.scene.sensors = (ground_contact_sensor(FALL_BODIES), leg_ball_sensor())

    # One clip; RSI over [0, strike] is the command's. No pose/joint jitter at RSI:
    # mid-flip it is a different motion, not noise (the robustness domain is the noise).
    cfg.commands["motion"] = mdp.BicycleKickCommandCfg(
        motion_file=motion_file,
        dataset_dir=motion_dir,
        future_steps=5,
        resampling_time_range=(1e9, 1e9),
        debug_vis=True,
        pose_range={},
        velocity_range={},
        joint_position_range=(0.0, 0.0),
        ball_name=BALL_BODY_NAME,
        contact_sensor_name=LEG_BALL_SENSOR_NAME,
        ball_radius=SOCCER_BALL["radius"],
        goal=goal,
    )

    cfg.terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell": TerminationTermCfg(func=illegal_contact, params={"sensor_name": GROUND_CONTACT_SENSOR_NAME}),
    }
    cfg.rewards = {
        **_tracking(tracking_weight),
        "goal_scored": RewardTermCfg(func=mdp.goal_scored, weight=10.0, params=_P),
        # Shaping, OFF (weight 0: mjlab skips it). Turn one on with a theory, e.g.
        # `--env.rewards.ball-aim.weight 5` / `--env.rewards.leg-ball-proximity.weight 1`.
        "leg_ball_proximity": RewardTermCfg(func=mdp.leg_ball_proximity, weight=0.0, params=_P),
        "ball_aim": RewardTermCfg(func=mdp.ball_aim, weight=0.0, params=_P),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1),
        "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
    }
    cfg.observations = base_obs(ObsCtx(p=_P), profile)

    apply_robot_robustness(cfg)
    apply_obs_noise(cfg)
    # INVARIANT: play overrides are LAST — they subtract from the assembled domain.
    if play:
        _play_overrides(cfg)
    return cfg


def _play_overrides(cfg: ManagerBasedRlEnvCfg) -> None:
    """Eval build: standing start at frame 0, nominal serve (the base meets it), no domain.
    `--env.commands.motion.serve.scale 1` serves the full training spread."""
    cfg.scene.num_envs = 4
    cmd = cfg.commands["motion"]
    cmd.start_from_zero = True
    cmd.serve.curriculum_iterations, cmd.serve.scale = 0, 0.0
    strip_domain(cfg)
    for group in cfg.observations.values():
        group.enable_corruption = False

