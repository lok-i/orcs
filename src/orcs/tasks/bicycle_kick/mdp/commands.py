"""BicycleKickCommand — the flip reference + a ball served onto its strike, online.

The robot half is the stock multi-clip timeline. The ball rides the SAME
timeline: its state is analytic in the clip phase, so one term covers both a
fresh serve and RSI mid-flight. Nothing about the serve looks at the goal, and
nothing snipes a foot: the throw only has to reach a LEG — contact anywhere on
it counts; the rest is the policy's.

**Throw = an ARRIVAL state, release derived** (Dodge's lesson: sample the
window, derive speed). The aim is a point on either leg's knee->foot segment at
the strike frame t*, as the frozen base realizes it (`metadata.legs`, from
`orcs-make-bicycle-kick`). At curriculum scale s in [0, 1]:

    aim        p_a = lerp(knee_k, foot_k, a) + R_yaw (0, dy, dz)
               k ~ {left, right}, a ~ U(0, 1), |dy| <= s lateral, |dz| <= s vertical
    arrival    t_a = t* + dt                          |dt| <= s timing_s
    velocity   v_in: horizontal speed, bearing = a CROSS from the struck leg's outside
               (`cross_deg` off head-on) +- s azimuth, descent angle
    release    on the EQUIPOTENTIAL band z_s (a thrower's hand):
               z_s = z_a - v_z tau - g tau^2 / 2  ->  tau,   p_s = p_a - v_in tau - g tau^2 z / 2

At s = 0 the ball arrives ON the base's own leg, so contact — and the task
reward — happens from iteration zero; s widens it past where the base reaches.
A cross, not head-on: a head-on ball comes FROM the goal side and the backward
leg sweep returns it there. Frozen SuperMimic, nominal serve, 128 envs:

    cross_deg   0 (head-on)   45     60     75     90
    contact     87 %          83 %   84 %   73 %   73 %
    free goals  27 %           4 %    3 %    3 %    5 %

60 deg keeps contact near-certain and the goal the policy's to earn.

Latches per episode: served -> touched (first leg contact; which side) ->
released (first step the ball is free again: `aim_miss` is taken there, once) and
scored (ball wholly behind the goal line, inside the net; served is enough, touched is
not required, so the frozen base's free goals are the baseline the policy must beat).
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from orcs.core.data.scan import scan_flat
from orcs.core.mdp.commands import MultiClipMotionCommand, MultiClipMotionCommandCfg

__all__ = ["GoalCfg", "BicycleKickCommand", "BicycleKickCommandCfg", "ServeCfg"]

MISS_MAX = 5.0
"""Miss (m) for a ball that never heads for the goal plane (logged; `ball_aim` reads it)."""


@dataclass
class ServeCfg:
    """Arrival-state throw model; every spread scales with the curriculum s."""

    curriculum_iterations: int = 3000
    """s ramps 0 -> 1 over this many policy updates; 0 = hold `scale`."""
    scale: float = 1.0
    lateral: float = 0.25
    """Aim jitter half-range across the throw (m), on top of the leg sample."""
    vertical: float = 0.15
    timing_s: float = 0.06
    speed_xy: tuple[float, float] = (3.0, 6.0)
    cross_deg: float = 60.0
    """Nominal arrival bearing off head-on, from the struck leg's outside (Ronaldo's cross)."""
    azimuth_deg: float = 45.0
    descent_deg: tuple[float, float] = (10.0, 50.0)
    release_z: tuple[float, float] = (0.8, 1.2)
    """The equipotential band: release heights (m)."""
    nominal_release_z: float = 1.0
    park_z: float = 8.0


@dataclass
class GoalCfg:
    """Goal pose in the env frame (mouth centre, net along yaw's +x) + its size."""

    pos: tuple[float, float, float] = (-4.0, 0.0, 0.0)
    yaw: float = math.pi
    width: float = 5.124
    height: float = 1.708
    depth: float = 1.4


@dataclass(kw_only=True)
class BicycleKickCommandCfg(MultiClipMotionCommandCfg):
    ball_name: str = "ball"
    contact_sensor_name: str = "leg_ball_contact"
    ball_radius: float = 0.11
    serve: ServeCfg = field(default_factory=ServeCfg)
    goal: GoalCfg = field(default_factory=GoalCfg)

    def build(self, env: ManagerBasedRlEnv) -> BicycleKickCommand:
        return BicycleKickCommand(self, env)


class BicycleKickCommand(MultiClipMotionCommand):
    cfg: BicycleKickCommandCfg

    # ── setup ──

    def _init_task(self) -> None:
        cfg, env, dev, n = self.cfg, self._env, self.device, self.num_envs
        assert self.motion.n_clips == 1, "the serve rides ONE reference clip"
        meta = json.loads(Path(scan_flat(cfg.dataset_dir)[0]).with_name("metadata.json").read_text())
        self.strike_frame = int(meta["contact_frame"])
        legs = meta["legs"]
        self._knee = torch.tensor([legs[k]["knee"] for k in ("left", "right")], device=dev, dtype=torch.float)
        self._foot = torch.tensor([legs[k]["foot"] for k in ("left", "right")], device=dev, dtype=torch.float)
        v0 = torch.tensor(meta["strike"]["v_in"], device=dev, dtype=torch.float)
        self._h0 = float(v0[:2].norm())
        self._dir0 = math.atan2(float(v0[1]), float(v0[0]))
        self._descent0 = math.degrees(math.atan2(-float(v0[2]), self._h0))
        self.ball = env.scene[cfg.ball_name]
        self._g = -float(env.sim.mj_model.opt.gravity[2])
        names = env.scene.sensors[cfg.contact_sensor_name].primary_names
        self._right_cols = torch.tensor(["right_" in n for n in names], device=dev)
        # RSI over [0, strike]: the episode always contains the serve or the strike.
        self._init_phase_max = min(1.0, (self.strike_frame + 1) / float(self.motion.clip_lengths[0]))

        g = cfg.goal
        self._goal_c = torch.tensor(g.pos, device=dev, dtype=torch.float)
        self._goal_n = torch.tensor([math.cos(g.yaw), math.sin(g.yaw), 0.0], device=dev)
        self._goal_l = torch.tensor([-math.sin(g.yaw), math.cos(g.yaw), 0.0], device=dev)

        z = lambda *s_, dt=torch.float: torch.zeros(n, *s_, device=dev, dtype=dt)  # noqa: E731
        self._t_rel, self._t_arr = z(), z()
        self._p_rel, self._v_rel = z(3), z(3)
        self.served, self.touched, self.released, self.scored = (z(dt=torch.bool) for _ in range(4))
        self.release_now, self.score_now = z(dt=torch.bool), z(dt=torch.bool)
        self._legs = torch.tensor([self.robot.find_bodies(f"{k}_(knee|ankle_roll)_link", preserve_order=True)[0]
                                   for k in ("left", "right")], device=dev)  # (2 sides, knee/ankle): proximity
        self.side = z(dt=torch.long) - 1
        self.aim_miss = z() + MISS_MAX
        for k in ("serve_scale", "touched", "side_right", "scored", "aim_miss"):
            self.metrics[k] = z()

    # ── serve model ──

    def scale(self) -> float:
        sv = self.cfg.serve
        if sv.curriculum_iterations <= 0:
            return sv.scale
        return min(1.0, getattr(self._env, "policy_update_count", 0) / sv.curriculum_iterations)

    def _sample_serve(self, ids: torch.Tensor) -> None:
        sv, m, dev, s = self.cfg.serve, len(ids), self.device, self.scale()
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(m, device=dev)  # noqa: E731
        lerp = lambda a, b: a + s * (b - a)  # noqa: E731
        k = torch.randint(0, 2, (m,), device=dev)  # struck leg: 0 left, 1 right
        yaw = self._dir0 + (2 * k - 1) * math.radians(sv.cross_deg) + math.radians(sv.azimuth_deg) * s * u(-1.0, 1.0)
        h = u(lerp(self._h0, sv.speed_xy[0]), lerp(self._h0, sv.speed_xy[1]))
        desc = torch.deg2rad(u(lerp(self._descent0, sv.descent_deg[0]), lerp(self._descent0, sv.descent_deg[1])))
        v_in = torch.stack([h * torch.cos(yaw), h * torch.sin(yaw), -h * torch.tan(desc)], -1)
        side = torch.stack([-torch.sin(yaw), torch.cos(yaw), torch.zeros_like(yaw)], -1)
        a = u(0.0, 1.0)[:, None]
        p_a = self._knee[k] + a * (self._foot[k] - self._knee[k]) + side * (s * sv.lateral * u(-1.0, 1.0))[:, None]
        p_a[:, 2] += s * sv.vertical * u(-1.0, 1.0)
        t_a = self.strike_frame * self._env.step_dt + s * sv.timing_s * u(-1.0, 1.0)
        z_s = u(lerp(sv.nominal_release_z, sv.release_z[0]), lerp(sv.nominal_release_z, sv.release_z[1]))
        vz = v_in[:, 2]
        tau = (-vz + torch.sqrt(vz.square() + 2 * self._g * (p_a[:, 2] - z_s).clamp(min=0.0))) / self._g
        acc = torch.tensor([0.0, 0.0, -self._g], device=dev)
        self._t_arr[ids], self._t_rel[ids] = t_a, t_a - tau
        self._p_rel[ids] = p_a - v_in * tau[:, None] + 0.5 * acc * tau.square()[:, None]
        self._v_rel[ids] = v_in - acc * tau[:, None]

    def _ball_state(self, ids: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Analytic in-flight state at clip time t (s), env frame."""
        d = (t - self._t_rel[ids])[:, None]
        acc = torch.tensor([0.0, 0.0, -self._g], device=self.device)
        return self._p_rel[ids] + self._v_rel[ids] * d + 0.5 * acc * d.square(), self._v_rel[ids] + acc * d

    def _write_ball(self, ids: torch.Tensor, pos: torch.Tensor, vel: torch.Tensor) -> None:
        pose = torch.zeros(len(ids), 7, device=self.device)
        pose[:, :3], pose[:, 3] = pos + self._env.scene.env_origins[ids], 1.0
        twist = torch.zeros(len(ids), 6, device=self.device)
        twist[:, :3] = vel
        self.ball.write_root_link_pose_to_sim(pose, env_ids=ids)
        self.ball.write_root_link_velocity_to_sim(twist, env_ids=ids)

    def _park(self, ids: torch.Tensor) -> None:
        pos = torch.zeros(len(ids), 3, device=self.device)
        pos[:, 2] = self.cfg.serve.park_z
        self._write_ball(ids, pos, torch.zeros_like(pos))

    # ── timeline hooks ──

    def _reset_task(self, env_ids, clip_ids, time_steps, origins) -> None:
        self._sample_serve(env_ids)
        now = (time_steps - self.motion.clip_offsets[clip_ids]).float() * self._env.step_dt
        for flag in (self.served, self.touched, self.released, self.scored, self.release_now, self.score_now):
            flag[env_ids] = False
        self.side[env_ids], self.aim_miss[env_ids] = -1, MISS_MAX
        flying = (now >= self._t_rel[env_ids]) & (now <= self._t_arr[env_ids])
        # RSI past this serve's arrival: a landing-only episode. Its ball never comes: held parked
        # (re-parked every step like any waiting ball), not dropped from park height onto the robot.
        spent = now > self._t_arr[env_ids]
        self._t_rel[env_ids[spent]] = math.inf
        self.served[env_ids] = flying
        if flying.any():
            ids = env_ids[flying]
            self._write_ball(ids, *self._ball_state(ids, now[flying]))
        if (~flying).any():
            self._park(env_ids[~flying])

    def _update_task(self) -> None:
        # Physics is one frame ahead of `time_steps` here (it advances after this hook).
        dt = self._env.step_dt
        now = (self.time_steps - self.motion.clip_offsets[self._clip_ids] + 1).float() * dt
        self.release_now[:] = False
        self.score_now[:] = False

        wait = ~self.served
        go = wait & (now >= self._t_rel)
        if (wait & ~go).any():
            self._park(wait.nonzero().squeeze(-1)[~go[wait]])
        if go.any():
            ids = go.nonzero().squeeze(-1)
            self._write_ball(ids, *self._ball_state(ids, now[ids]))
            self.served[ids] = True

        found = self._env.scene.sensors[self.cfg.contact_sensor_name].data.found > 0  # (B, leg links)
        hit = found.any(-1) & self.served & ~self.touched
        self.side[hit] = (found[hit] & self._right_cols).any(-1).long()
        self.touched |= hit
        rel = self.touched & ~self.released & ~found.any(-1)
        if rel.any():
            self.released |= rel
            self.release_now |= rel
            self.aim_miss = torch.where(rel, self._aim_miss(), self.aim_miss)
        inside = self._in_goal() & self.served & ~self.scored
        self.scored |= inside
        self.score_now |= inside

    # ── goal geometry ──

    def ball_pos_env(self) -> torch.Tensor:
        return self.ball.data.root_link_pos_w - self._env.scene.env_origins

    def _aim_miss(self) -> torch.Tensor:
        """Ballistic crossing of the goal-mouth plane vs the mouth (0 inside), from the free ball now."""
        g, r = self.cfg.goal, self.cfg.ball_radius
        p, v = self.ball_pos_env(), self.ball.data.root_link_lin_vel_w
        vn = v @ self._goal_n
        t = ((self._goal_c - p) @ self._goal_n / vn.clamp(min=1e-3)).clamp(min=0.0)
        q = p + v * t[:, None]
        q[:, 2] = (q[:, 2] - 0.5 * self._g * t.square()).clamp(min=r)  # a ball that lands first still rolls in
        lat = ((q - self._goal_c) @ self._goal_l).abs()
        miss = torch.sqrt((lat - (g.width / 2 - r)).clamp(min=0).square() + (q[:, 2] - (g.height - r)).clamp(min=0).square())
        return torch.where(vn > 0.1, miss, torch.full_like(miss, MISS_MAX))

    def _in_goal(self) -> torch.Tensor:
        g, r = self.cfg.goal, self.cfg.ball_radius
        d = self.ball_pos_env() - self._goal_c
        x, y = d @ self._goal_n, d @ self._goal_l
        return (x > r) & (x < g.depth) & (y.abs() < g.width / 2) & (d[:, 2] < g.height)

    def time_to_arrival(self) -> torch.Tensor:
        now = (self.time_steps - self.motion.clip_offsets[self._clip_ids]).float() * self._env.step_dt
        return self._t_arr - now

    # ── debug viz ──

    def _debug_vis_impl(self, visualizer) -> None:
        """Reference ghost = the ROBOT only (the stock ghost copies the whole scene: it drew a
        phantom goal from the net's visual geoms, and no ball, whose one geom is a collider),
        plus the serve's planned ball — on the real one until contact, then the un-kicked arc."""
        ids = visualizer.get_env_indices(self.num_envs)
        if not ids:
            return
        if self._ghost_model is None:
            gm = copy.deepcopy(self._env.sim.mj_model)
            mine = set(self.robot.indexing.geom_ids.cpu().tolist())
            for gi in range(gm.ngeom):
                visual = gm.geom_contype[gi] == 0 and gm.geom_conaffinity[gi] == 0
                gm.geom_rgba[gi] = self._ghost_color if (gi in mine and visual) else 0.0
            self._ghost_model = gm
        fj = self.robot.indexing.free_joint_q_adr.cpu().numpy()
        jq = self.robot.indexing.joint_q_adr.cpu().numpy()
        now = (self.time_steps - self.motion.clip_offsets[self._clip_ids]).float() * self._env.step_dt
        show = self.served & (now >= self._t_rel) & (now <= self._t_arr + 0.3)
        all_ids = torch.arange(self.num_envs, device=self.device)
        planned = self._ball_state(all_ids, now)[0] + self._env.scene.env_origins
        for b in ids:
            qpos = np.zeros(self._env.sim.mj_model.nq)
            qpos[fj[0:3]] = self.body_pos_w[b, 0].cpu().numpy()
            qpos[fj[3:7]] = self.body_quat_w[b, 0].cpu().numpy()
            qpos[jq] = self.joint_pos[b].cpu().numpy()
            visualizer.add_ghost_mesh(qpos, model=self._ghost_model, label=f"ghost_{b}")
            if bool(show[b]):
                visualizer.add_sphere(center=planned[b].cpu().numpy(), radius=self.cfg.ball_radius,
                                      color=tuple(float(c) for c in self._ghost_color), label=f"ghost_ball_{b}")

    def _update_metrics(self) -> None:
        super()._update_metrics()
        self.metrics["serve_scale"][:] = self.scale()
        self.metrics["touched"] = self.touched.float()
        self.metrics["side_right"] = (self.side == 1).float()
        self.metrics["scored"] = self.scored.float()
        self.metrics["aim_miss"] = self.aim_miss
