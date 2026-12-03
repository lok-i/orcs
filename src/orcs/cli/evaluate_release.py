"""Complete-episode regression check for a package's released actors (default: ORCS).

GPU work is deliberately outside pytest. Run this file with an older environment's
Python to measure that environment without installing or changing its packages.
`--package` selects whose release manifest and packaged reference are used.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import statistics
import subprocess
import sys
import zipfile
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path

import numpy as np

PROTOCOL = {
    "version": 1,
    "seeds": [42, 43, 44],
    "clips": "first, middle, last allowed clip; frame zero",
    "episodes": "one complete episode per world per seed; play configuration",
    "worlds": "one per object/tile; eight for Dodge",
    "precision": "FP32 inference, TF32 enabled; default nondeterministic physics",
    "reference_repeats": 5,
    "sigma_multiplier": 3.0,
    "relative_floor": 0.02,
    "absolute_floor": 0.1,
}


def evaluation_protocol(num_envs: int | None = None) -> dict:
    protocol = deepcopy(PROTOCOL)
    if num_envs is None:
        return protocol
    if num_envs < 1:
        raise ValueError("--num-envs must be positive")
    return dict(protocol, num_envs=num_envs,
                worlds="fixed count per task; round-robin object/tile roster")


def world_roster(labels: list[str], num_envs: int | None = None) -> tuple[list[str], list[int]]:
    count = len(labels) if num_envs is None else num_envs
    if count < len(labels):
        raise ValueError(f"Need at least {len(labels)} worlds to cover this task's roster")
    indices = [i % len(labels) for i in range(count)]
    return [labels[i] for i in indices], indices


def _canonical(value):
    """JSON value with floats at 12 significant digits: staging float noise is not identity."""
    if isinstance(value, float):
        return float(f"{value:.12g}") + 0.0
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_canonical(v) for v in value]
    return value


def digest(path: Path) -> str:
    # Staging may rewrite a .json with last-ULP float noise across hosts.
    if path.suffix == ".json":
        return hashlib.sha256(json.dumps(
            _canonical(json.loads(path.read_text())), sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode()).hexdigest()
    # Staging may rewrite a .npz with different ZIP timestamps/compression.
    if path.suffix == ".npz":
        result = hashlib.sha256()
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                result.update(name.encode())
                result.update(archive.read(name))
        return result.hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class EpisodeBatch:
    """Count the first episode of every world, including its terminal reward."""

    def __init__(self, count: int):
        self.returns = np.zeros(count, dtype=np.float64)
        self.lengths = np.zeros(count, dtype=np.int64)
        self.complete = np.zeros(count, dtype=bool)
        self.ends: list[dict | None] = [None] * count

    def step(self, rewards, terminated, truncated, reasons):
        if not np.isfinite(rewards).all():
            raise ValueError("Nonfinite reward")
        live = ~self.complete
        self.returns[live] += np.asarray(rewards)[live]
        self.lengths[live] += 1
        for i in np.flatnonzero(live & (np.asarray(terminated) | truncated)):
            self.ends[i] = {
                "terminated": bool(terminated[i]), "truncated": bool(truncated[i]),
                "reasons": [name for name, flags in reasons.items() if flags[i]],
            }
            self.complete[i] = True

    def finish(self, cases: list[dict]) -> list[dict]:
        if len(cases) != len(self.complete) or not self.complete.all():
            raise ValueError("Incomplete evaluation cases (no censored episodes allowed)")
        return [
            dict(case, return_=float(ret), length=int(length), **end)
            for case, ret, length, end in zip(
                cases, self.returns, self.lengths, self.ends, strict=True
            )
        ]


def summarize(runs: list[list[dict]]) -> dict:
    means = [statistics.mean(e["return_"] for e in run) for run in runs]
    mean = statistics.mean(means)
    std = statistics.stdev(means) if len(means) > 1 else 0.0
    return {
        "mean": mean, "run_means": means, "run_mean_std": std,
        "tolerance": max(PROTOCOL["sigma_multiplier"] * std,
                         PROTOCOL["relative_floor"] * abs(mean),
                         PROTOCOL["absolute_floor"]),
    }


def identity_signature(identity: dict) -> dict:
    """Keep exact input/episode coverage checks without shipping repeated records."""
    if "cases" not in identity:
        return identity

    def fingerprint(value):
        return hashlib.sha256(json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode()).hexdigest()

    return {"checkpoint_sha256": identity["checkpoint_sha256"],
            "inputs_sha256": fingerprint(identity["inputs"]),
            "cases_sha256": fingerprint(identity["cases"]),
            "case_count": len(identity["cases"])}


def certificate(report: dict, source_sha256: str) -> dict:
    """Compact a successful baseline; retain its measured values and provenance."""
    if report["status"] != "passed":
        raise ValueError("Cannot certify a failed calibration")
    return {
        "schema": "orcs.release-reference.v1", "status": "passed",
        "protocol": report["protocol"], "release": report["release"],
        "provenance": report["provenance"], "source_report_sha256": source_sha256,
        "tasks": {task: {"identity": identity_signature(result["identity"]),
                         "summary": result["summary"]}
                  for task, result in report["tasks"].items()},
    }


def compare(reference: dict, candidate: dict) -> dict:
    if identity_signature(candidate["identity"]) != identity_signature(reference["identity"]):
        raise ValueError("Checkpoint, input data, or case coverage differs from reference")
    cases = candidate["identity"]["cases"]
    for run in candidate["runs"]:
        if len(run) != len(cases) or any(
            any(episode.get(k) != v for k, v in case.items())
            or episode["length"] < 1
            or not (episode["terminated"] or episode["truncated"])
            for episode, case in zip(run, cases, strict=True)
        ):
            raise ValueError("Incomplete or mismatched evaluation cases")
    actual = summarize(candidate["runs"])["mean"]
    expected = reference["summary"]
    delta = actual - expected["mean"]
    if not all(math.isfinite(v) for v in (actual, delta, expected["tolerance"])):
        raise ValueError("Nonfinite comparison")
    return {"reference": expected["mean"], "current": actual, "delta": delta,
            "tolerance": expected["tolerance"],
            "passed": abs(delta) <= expected["tolerance"]}


def provenance(device: str) -> dict:
    import torch

    from orcs.core.paths import assets_source

    packages, sources = {}, {}
    for name in ("mjlab", "mujoco", "mujoco-core", "mujoco-warp", "warp-lang",
                 "torch", "rsl-rl-lib", "orcs"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    paths = {name: Path(importlib.import_module(name).__file__) for name in
             ("orcs", "mjlab", "mujoco_warp", "mocke", "rsl_rl", "assets")}
    paths["asset_inputs"] = assets_source() / "__init__.py"
    for name, path in paths.items():
        directory = path.parent
        # A wheel in <repo>/.venv is not a checkout of that enclosing repo.
        tracked = subprocess.run(
            ["git", "-C", str(directory), "ls-files", "--error-unmatch", str(path)],
            capture_output=True)
        if tracked.returncode:
            continue
        sha = subprocess.run(["git", "-C", str(directory), "rev-parse", "HEAD"],
                             capture_output=True, text=True)
        if sha.returncode == 0:
            diff = subprocess.check_output(
                ["git", "-C", str(directory), "diff", "HEAD", "--", "."])
            sources[name] = {"commit": sha.stdout.strip(),
                             "tracked_diff_sha256": hashlib.sha256(diff).hexdigest()}
    return {"measured_at": datetime.now(timezone.utc).isoformat(),
            "python": sys.version.split()[0], "packages": packages, "sources": sources,
            "gpu": torch.cuda.get_device_name(device), "cuda": torch.version.cuda,
            "evaluator_sha256": digest(Path(__file__))}


def evaluate(task: str, device: str, num_envs: int | None = None,
             package: str = "orcs", configure=None) -> dict:
    """One repetition of every seed. `configure(cfg)` applies a consumer's run options."""
    # mjlab must discover task entry points before ORCS imports task modules.
    import mjlab  # noqa: F401
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends

    from orcs.release import ensure_released_model, release_manifest

    configure_torch_backends()
    cfg = load_env_cfg(task, play=True)  # Missing registration/data is an error.
    if configure is not None:
        configure(cfg)
    motion_cfg = cfg.commands["motion"]
    tile_keys = list(getattr(motion_cfg, "tile_keys", ()))
    object_names = list(getattr(motion_cfg, "ordered_object_names", None) or ())
    family = task.split("-")[1].lower()  # Orcs-Dodge-* -> "dodge"
    labels, roster_ids = world_roster(
        tile_keys or object_names or [f"{family}-{i}" for i in range(8)], num_envs)
    cfg.scene.num_envs = len(labels)
    cfg.seed = PROTOCOL["seeds"][0]
    agent_cfg = load_rl_cfg(task)
    checkpoint = ensure_released_model(task, package=package)
    base = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
        runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(
            env, asdict(agent_cfg), device=device)
        runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True,
                    map_location=device)
        policy = runner.get_inference_policy(device=device)
        command = base.command_manager.get_term("motion")
        world_ids = torch.arange(len(labels), device=device)
        if tile_keys:
            tiles = torch.tensor(roster_ids, device=device)
            terrain = base.scene.terrain
            terrain.terrain_types[:] = tiles // motion_cfg.n_rows
            terrain.terrain_levels[:] = tiles % motion_cfg.n_rows
            terrain.env_origins[:] = terrain.terrain_origins[
                terrain.terrain_levels, terrain.terrain_types]
        elif object_names:
            actual = base.sim.world_to_variant[motion_cfg.object_entity_name]
            if actual.tolist() != roster_ids:
                raise ValueError("Object worlds are not in the expected roster order")

        motion_files = [Path(p) for p in command.motion.motion_files]
        inputs = {}
        for i, path in enumerate(motion_files):
            for name in (path.name, "object_motion.npz", "smpl_motion.npz",
                         "contact_matrix.npz", "metadata.json"):
                source = path.with_name(name)
                inputs[f"motion/{i}/{name}"] = digest(source) if source.exists() else None
        if tile_keys:
            for sub in cfg.scene.terrain.terrain_generator.sub_terrains.values():
                for level in sub.levels:
                    directory = sub.root / sub.family / f"level_{level:.2f}"
                    tile = directory / "tile.json"
                    inputs[f"terrain/{sub.family}/{level}/tile.json"] = digest(tile)
                    for mesh in json.loads(tile.read_text()).get("meshes", ()):
                        inputs[f"terrain/{sub.family}/{level}/{mesh['file']}"] = digest(
                            directory / mesh["file"])

        allowed = command._clip_allowance(world_ids)
        choices = [
            list(range(len(motion_files))) if allowed is None else
            torch.nonzero(row).flatten().tolist() for row in (
                [None] * len(labels) if allowed is None else allowed)
        ]
        if any(not row for row in choices):
            raise ValueError("A scheduled world has no allowed clips")
        episodes, cases = [], []
        for k, seed in enumerate(PROTOCOL["seeds"]):
            print(f"[evaluate] {task}: seed {seed}, {len(labels)} worlds", flush=True)
            selected = torch.tensor([row[k * (len(row) - 1) // 2] for row in choices],
                                    device=device)

            # Evaluation-only sampling override; resets still use the task's RSI.
            def sample(env_ids, selected=selected):
                clips = selected[env_ids]
                return clips, command.motion.clip_offsets[clips]

            command._sample_init_frame = sample
            env.seed(seed)
            if hasattr(policy, "reset"):
                policy.reset(torch.ones(len(labels), device=device, dtype=torch.bool))
            obs, _ = env.reset()
            batch_cases = [{"seed": seed, "world": i, "case": label,
                            "clip": int(selected[i]), "start_frame": 0}
                           for i, label in enumerate(labels)]
            cases.extend(batch_cases)
            batch = EpisodeBatch(len(labels))
            for _ in range(base.max_episode_length + 1):
                with torch.no_grad():
                    if not all(torch.isfinite(t).all() for t in obs.values()):
                        raise ValueError("Nonfinite observation")
                    action = policy(obs)
                    if not torch.isfinite(action).all():
                        raise ValueError("Nonfinite action")
                    obs, reward, dones, _ = env.step(action)
                    if hasattr(policy, "reset"):
                        policy.reset(dones)
                manager = base.termination_manager
                batch.step(reward.cpu().numpy(), manager.terminated.cpu().numpy(),
                           manager.time_outs.cpu().numpy(),
                           {n: manager.get_term(n).cpu().numpy()
                            for n in manager.active_terms})
                if batch.complete.all():
                    break
            episodes.extend(batch.finish(batch_cases))
        return {
            "identity": {"checkpoint_sha256": release_manifest(package)["models"][task][
                "checkpoint"]["sha256"], "inputs": inputs, "cases": cases},
            "runs": [episodes],
        }
    finally:
        base.close()


def main(argv=None, *, package: str = "orcs", configure=None):
    """`configure(cfg)` (optional) is recorded in provenance, never in the protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", help="Default: every released task")
    parser.add_argument("--package", default=package,
                        help="Release owner: its manifest and packaged reference")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int,
                        help="Worlds per task; defaults to the reference's count and must match it")
    parser.add_argument("--reference", type=Path, help="Default: packaged reference")
    parser.add_argument("--output", type=Path, default=Path("logs/release_returns.json"),
                        help="Full episode report, including when recording a reference")
    parser.add_argument("--record-reference", type=Path,
                        help="Explicitly calibrate a NEW file on a trusted stack")
    args = parser.parse_args(argv)
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num-envs must be positive")
    import mjlab  # noqa: F401

    from orcs.release import release_manifest

    manifest = release_manifest(args.package)
    tasks = [args.task] if args.task else list(manifest["models"])
    if set(tasks) - manifest["models"].keys():
        parser.error("Task has no released checkpoint")
    if args.record_reference and (args.task or args.record_reference.exists()):
        parser.error("Reference recording requires all tasks and a new output path")
    if args.record_reference and args.record_reference.resolve() == args.output.resolve():
        parser.error("The episode report and reference must have different paths")
    reference = None
    if not args.record_reference:
        resource = args.reference or files(args.package).joinpath("release_returns.json")
        reference = json.loads(resource.read_text())
        if args.num_envs is None:
            args.num_envs = reference["protocol"].get("num_envs")
        protocol = evaluation_protocol(args.num_envs)
        if reference["protocol"] != protocol:
            parser.error(
                "Reference protocol mismatch: requested --num-envs "
                f"{args.num_envs or 'task default'}, reference uses "
                f"{reference['protocol'].get('num_envs', 'task default')}. "
                "Use --reference with matching world counts; create a separate file "
                "on the trusted baseline stack using --record-reference and --num-envs.")
        if reference["release"] != manifest["revision"]:
            parser.error("Reference release mismatch")
        if set(reference["tasks"]) != set(manifest["models"]):
            parser.error("Reference must cover every released task")
        if reference["status"] != "passed":
            parser.error("Reference calibration did not pass")
        if args.output.resolve() == Path(str(resource)).resolve():
            parser.error("The report must not overwrite its reference")
    protocol = evaluation_protocol(args.num_envs)
    report = {"schema": "orcs.release-returns.v1", "protocol": protocol,
              "release": manifest["revision"], "provenance": provenance(args.device),
              "tasks": {}, "status": "running"}
    report["provenance"]["configure"] = None if configure is None else repr(configure)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failed = False
    for task in tasks:
        try:
            result = None
            repeats = PROTOCOL["reference_repeats"] if args.record_reference else 1
            for repeat in range(repeats):
                print(f"[evaluate] {task}: repetition {repeat + 1}/{repeats}", flush=True)
                current = evaluate(task, args.device, args.num_envs,
                                   package=args.package, configure=configure)
                if result is None:
                    result = current
                else:
                    if current["identity"] != result["identity"]:
                        raise ValueError("Reference repetition changed input cases")
                    result["runs"].extend(current["runs"])
                gc.collect()
                import torch

                torch.cuda.empty_cache()
            result["summary"] = summarize(result["runs"])
            if reference:
                result["comparison"] = compare(reference["tasks"][task], result)
                failed |= not result["comparison"]["passed"]
                print(f"[evaluate] {task}: {result['comparison']}", flush=True)
            report["tasks"][task] = result
        except Exception as exc:
            failed = True
            report["tasks"][task] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[evaluate] {task}: FAILED: {exc}", file=sys.stderr, flush=True)
    report["status"] = "failed" if failed else "passed"
    with args.output.open("w") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    # A failed calibration is diagnostic only; never publish it as a reference.
    if args.record_reference and not failed:
        args.record_reference.parent.mkdir(parents=True, exist_ok=True)
        with args.record_reference.open("x") as stream:
            json.dump(certificate(report, digest(args.output)), stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"[evaluate] reference: {args.record_reference}", flush=True)
    print(f"[evaluate] {report['status']}: {args.output}", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
