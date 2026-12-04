"""Build the BicycleKick reference from YOUR BONES-SEED copy: stage -> resample -> base-realized strike.

    orcs-make-bicycle-kick [--source <g1.tar.gz | flip_360_001__A304.csv | a dir holding either>]

1. stage: copy the one clip out of `--source` (else `$BONES_SEED_DIR`) to `<DATA_ROOT>/boneseed/`;
   a staged clip is reused, so rebuilds need no source;
2. resample: the G1 CSV (120 fps; cm, extrinsic-xyz deg, MuJoCo joint order) -> 50 fps, mjlab's
   resampler; re-frame: pelvis xy at the origin, heading +x at frame 0;
3. roll the frozen SuperMimic base out on it (nominal physics) and read the STRIKE off that rollout —
   the frame the right foot peaks overhead — and both legs' knee->foot segments there. The serve aims at
   those segments, so a ball meets the leg the base actually produces, not the kinematic one (~30 cm apart).

Writes `<DATA_ROOT>/bicycle_kick_motions/flip_kick/sample0/{motion.npz, metadata.json}`. CPU throughout:
mujoco-warp on GPU is run-to-run nondeterministic and this flip is bimodal there (strike frame 124 or 125).

**License.** Everything written here is DERIVED from BONES-SEED, whose terms forbid redistribution.
orcs ships this builder, never the clip: each user stages it from their own copy, and it stays on their machine.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
from pathlib import Path

import numpy as np
import torch

from orcs.cli._motion_npz import Fk, il_body_names
from orcs.core.paths import DATA_ROOT

G = 9.81
CLIP = "flip_360_001__A304"
STAGE = DATA_ROOT / "boneseed"
"""The one clip, staged from your BONES-SEED copy (gitignored, never shipped)."""
BONES_FPS, FPS = 120, 50
BUILDER = 3
"""Bump when the output changes: `sync_data.sh` rebuilds a reference whose metadata is older."""
LOB_SPEED_XY, LOB_APEX = 3.0, 0.5
"""Nominal serve: a slow head-on lob dropping in from 0.5 m above (easiest to meet)."""


def _qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)


def _qlog(q):
    q = q * np.sign(q[..., :1] + 1e-12)
    n = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    return 2 * np.arctan2(n, q[..., :1]) * q[..., 1:] / np.maximum(n, 1e-12)


def stage(source: str | None) -> Path:
    """Copy the clip out of `source` (else $BONES_SEED_DIR) into STAGE; without `source`, a staged clip wins."""
    dst = STAGE / f"{CLIP}.csv"
    if source is None and dst.is_file():
        return dst
    root = source or os.environ.get("BONES_SEED_DIR")
    if not root:
        raise SystemExit("no BONES-SEED clip: pass --source <g1.tar.gz>, or set $BONES_SEED_DIR "
                         "(docs/tasks/bicycle_kick.md#setup)")
    src = Path(root).expanduser()
    if src.is_dir():
        src = next(src.rglob(f"{CLIP}.csv"), None) or next(src.rglob("g1.tar.gz"), src)
    if not src.is_file():
        raise SystemExit(f"{root}: holds neither {CLIP}.csv nor g1.tar.gz")
    part = dst.with_suffix(".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".csv":
        shutil.copyfile(src, part)
    else:
        with tarfile.open(src, "r|*") as tar:  # streamed: read up to the clip, unpack nothing else
            m = next((m for m in tar if Path(m.name).name == f"{CLIP}.csv"), None)
            if m is None:
                raise SystemExit(f"{src}: no {CLIP}.csv inside")
            part.write_bytes(tar.extractfile(m).read())
    part.replace(dst)
    print(f"[orcs] staged {src} -> {dst}")
    return dst


def load(csv: Path) -> dict:
    """BONES-SEED G1 CSV -> canonical state at FPS: mjlab's resampler, pelvis xy 0, heading +x at frame 0."""
    from mjlab.scripts.csv_to_npz import MotionLoader

    names = [h.removesuffix("_dof") for h in csv.read_text().partition("\n")[0].strip().split(",")[7:]]
    raw = np.loadtxt(csv, delimiter=",", skiprows=1, ndmin=2)[:, 1:]  # drop Frame
    h = np.deg2rad(raw[:, 3:6]) / 2
    qx, qy, qz = (np.stack([np.cos(h[:, i]), *(np.sin(h[:, i]) * (j == i) for j in range(3))], -1) for i in range(3))

    class Bones(MotionLoader):
        def _load_motion(self) -> None:
            self.motion_base_poss_input, self.motion_base_rots_input, self.motion_dof_poss_input = (
                torch.tensor(a, dtype=torch.float32)
                for a in (raw[:, :3] / 100, _qmul(_qmul(qz, qy), qx), np.deg2rad(raw[:, 6:])))
            self.input_frames, self.duration = len(raw), (len(raw) - 1) / BONES_FPS

    m = Bones(str(csv), BONES_FPS, FPS, "cpu")
    pos, quat = m.motion_base_poss.double().numpy(), m.motion_base_rots.double().numpy()
    q0 = quat[0]
    yaw = np.arctan2(2 * (q0[0] * q0[3] + q0[1] * q0[2]), 1 - 2 * (q0[2] ** 2 + q0[3] ** 2))
    c, s = np.cos(-yaw), np.sin(-yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    q_yaw = np.array([np.cos(-yaw / 2), 0, 0, np.sin(-yaw / 2)])
    return dict(root_pos=(pos - np.r_[pos[0, :2], 0]) @ R.T, root_quat=_qmul(np.broadcast_to(q_yaw, quat.shape), quat),
                jp_mj=m.motion_dof_poss.double().numpy(), fps=float(FPS), names=names)


def write_motion(path: Path, st: dict, device: str) -> None:
    from mocke.mdp.joint_maps import MJ2IL
    dt, q = 1 / st["fps"], st["root_quat"]
    qn, qp = np.concatenate([q[1:], q[-1:]]), np.concatenate([q[:1], q[:-1]])
    span = np.r_[1, np.full(len(q) - 2, 2), 1] * dt
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    state = dict(root_pos=t(st["root_pos"]), root_quat=t(q), joint_pos=t(st["jp_mj"][:, MJ2IL]))
    vel = dict(root_lin_vel=t(np.gradient(st["root_pos"], dt, axis=0)),
               root_ang_vel=t(_qlog(_qmul(qn, qp * np.array([1, -1, -1, -1]))) / span[:, None]),
               joint_vel=t(np.gradient(st["jp_mj"], dt, axis=0)[:, MJ2IL]))
    fk = Fk(batch=min(len(q), 256), fps=st["fps"], device=device)
    if st["names"] != fk.mj_joint_names:
        raise SystemExit(f"not a BONES-SEED G1 clip (MuJoCo joint order): {st['names'][:3]}...")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, fps=np.array([int(st["fps"])]), joint_pos=state["joint_pos"].cpu().numpy(),
             joint_vel=vel["joint_vel"].cpu().numpy(), joint_names=np.array(fk.il_names),
             body_names=np.array(il_body_names()), **fk(state, vel))


@torch.no_grad()
def base_legs(motion: Path, device: str) -> dict:
    """Frozen SuperMimic rollout (nominal physics): per-frame knee + foot-centre positions, both legs."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.lab_api.math import quat_apply
    from mocke.supermimic.env_cfg import supermimic_tracking_env_cfg
    from rsl_rl.models import SuperMimicBaseModel

    from orcs.core.bases import SUPERMIMIC_CKPT

    cfg = supermimic_tracking_env_cfg(motion_file=str(motion), play=True, il_ordered=True)
    cfg.scene.num_envs = 1
    cfg.terminations = {k: v for k, v in cfg.terminations.items() if v.time_out}
    cfg.events = {k: e for k, e in cfg.events.items() if e.mode != "startup"}
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device), clip_actions=None)
    obs, _ = env.reset()
    pi = SuperMimicBaseModel(obs=obs, obs_groups={"actor": ["policy"]}, obs_set="actor", output_dim=29,
                             base_checkpoint=SUPERMIMIC_CKPT).to(device).eval()
    u = env.unwrapped
    robot, m = u.scene["robot"], u.sim.mj_model
    out = {}
    for side in ("left", "right"):
        foot = robot.find_bodies(f"{side}_ankle_roll_link")[0][0]
        knee = robot.find_bodies(f"{side}_knee_link")[0][0]
        bid = robot.indexing.body_ids[foot].item()
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_group[g] == 3]
        out[side] = (knee, foot, torch.tensor(m.geom_pos[geoms].mean(0), device=device, dtype=torch.float))
    T = int(u.command_manager.get_term("motion").motion.time_step_total)
    log = {s: ([], []) for s in out}
    org = u.scene.env_origins[0]
    for _ in range(T - 1):
        for side, (knee, foot, off) in out.items():
            d = robot.data
            log[side][0].append((d.body_link_pos_w[0, knee] - org).cpu().numpy())
            log[side][1].append((d.body_link_pos_w[0, foot] + quat_apply(d.body_link_quat_w[0, foot], off) - org).cpu().numpy())
        obs = env.step(pi(obs))[0]
    env.close()
    return {s: (np.array(k), np.array(f)) for s, (k, f) in log.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", help=f"your BONES-SEED g1.tar.gz, {CLIP}.csv, or a dir holding either "
                    "(default: the staged clip, else $BONES_SEED_DIR)")
    ap.add_argument("--out", default=str(DATA_ROOT / "bicycle_kick_motions" / "flip_kick" / "sample0"))
    ap.add_argument("--device", default="cpu", help="cpu: bit-repeatable on one machine (GPU rollouts are not)")
    ap.add_argument("--if-stale", action="store_true", help="skip a reference this builder already wrote")
    args = ap.parse_args()

    out = Path(args.out)
    built = out / "metadata.json"
    if args.if_stale and built.is_file() and json.loads(built.read_text()).get("builder", 0) >= BUILDER:
        print(f"[orcs] bicycle-kick reference up to date (builder {BUILDER}): {out}")
        return
    csv = stage(args.source)
    st = load(csv)
    write_motion(out / "motion.npz", st, args.device)

    legs = base_legs(out / "motion.npz", args.device)
    knee_r, foot_r = legs["right"]
    f = int(np.argmax(foot_r[:, 2]))  # the base's right foot at its overhead peak
    v = (foot_r[min(f + 1, len(foot_r) - 1)] - foot_r[max(f - 1, 0)]) * st["fps"] / 2
    u = -v[:2] / max(np.linalg.norm(v[:2]), 1e-6)
    v_in = [float(x) for x in (*(LOB_SPEED_XY * u), -np.sqrt(2 * G * LOB_APEX))]
    meta = dict(
        name=out.parent.name, source=csv.name, builder=BUILDER,
        license="Derived from BONES-SEED (bones-studio/seed): do NOT redistribute; regenerate with orcs-make-bicycle-kick.",
        frame="pelvis xy at the origin, heading +x at frame 0", fps=st["fps"], frames=len(st["jp_mj"]),
        contact_frame=f, foot="right", strike_from="base rollout (frozen SuperMimic, nominal physics)",
        strike=dict(v_in=v_in, v_foot=v.astype(float).tolist()),
        legs=dict(frame=f, **{s: dict(knee=k[f].astype(float).round(4).tolist(), foot=ft[f].astype(float).round(4).tolist())
                              for s, (k, ft) in legs.items()}),
    )
    built.write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[orcs] bicycle-kick reference: {meta['frames']} frames -> {out}")
    print(f"       strike f{f} (base right foot peak z {foot_r[f, 2]:.2f} m), serve v_in {np.round(v_in, 2).tolist()}")


if __name__ == "__main__":
    main()
