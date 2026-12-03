"""Scoring contracts; policy behavior is checked by orcs-evaluate-release on GPU."""

import json
import zipfile
from copy import deepcopy
from importlib.resources import files

import numpy as np
import pytest

from orcs.cli.evaluate_release import (
    PROTOCOL,
    EpisodeBatch,
    certificate,
    compare,
    digest,
    evaluation_protocol,
    identity_signature,
    main,
    summarize,
    world_roster,
)
from orcs.release import release_manifest


def test_terminal_reward_truncation_and_first_episode_only():
    batch = EpisodeBatch(3)
    batch.step([1, 2, 3], [True, False, False], [False, False, False],
               {"fall": [True, False, False]})
    batch.step([1000, 5, 7], [False, False, True], [False, True, True],
               {"timeout": [False, True, True], "fall": [False, False, True]})
    episodes = batch.finish([{}, {}, {}])
    assert [e["return_"] for e in episodes] == [1, 7, 10]
    assert [e["length"] for e in episodes] == [1, 2, 2]
    assert episodes[0]["reasons"] == ["fall"]
    assert episodes[1]["truncated"] and not episodes[1]["terminated"]
    assert episodes[2]["reasons"] == ["timeout", "fall"]


def test_incomplete_and_nonfinite_are_errors():
    batch = EpisodeBatch(2)
    batch.step([1, 1], [True, False], [False, False], {})
    with pytest.raises(ValueError, match="Incomplete"):
        batch.finish([{}, {}])
    with pytest.raises(ValueError, match="Nonfinite"):
        batch.step([np.nan, 1], [False, False], [False, False], {})


def test_tolerance_uses_run_means_not_episode_spread():
    result = summarize([[{"return_": 0}, {"return_": 200}],
                        [{"return_": 2}, {"return_": 202}]])
    assert result["mean"] == 101
    assert result["run_mean_std"] == pytest.approx(2**0.5)
    assert result["tolerance"] == pytest.approx(3 * 2**0.5)
    assert summarize([[{"return_": 100}]])["tolerance"] == 2
    assert summarize([[{"return_": 0}]])["tolerance"] == 0.1


@pytest.fixture
def reference():
    return {"identity": {"checkpoint_sha256": "actor", "cases": [{"seed": 42}],
                         "inputs": {"motion": "hash"}},
            "runs": [[{"seed": 42, "return_": 100, "length": 10,
                       "terminated": False, "truncated": True}]],
            "summary": {"mean": 100, "tolerance": 2}}


@pytest.mark.parametrize("score,passed", [(98, True), (102, True), (97, False), (103, False)])
def test_two_sided_regression_gate(reference, score, passed):
    candidate = deepcopy(reference)
    candidate["runs"][0][0]["return_"] = score
    compact = dict(reference, identity=identity_signature(reference["identity"]))
    assert compare(compact, candidate) == compare(reference, candidate)
    assert compare(compact, candidate)["passed"] is passed


@pytest.mark.parametrize("fault", ["missing", "case", "input", "unfinished", "nan"])
def test_invalid_coverage_cannot_pass(reference, fault):
    candidate = deepcopy(reference)
    episode = candidate["runs"][0][0]
    if fault == "missing":
        candidate["runs"][0].clear()
    elif fault == "case":
        episode["seed"] = 43
    elif fault == "input":
        candidate["identity"]["inputs"]["motion"] = "different"
    elif fault == "unfinished":
        episode["truncated"] = False
    else:
        episode["return_"] = float("nan")
    with pytest.raises(ValueError):
        compare(dict(reference, identity=identity_signature(reference["identity"])), candidate)


def test_npz_fingerprint_ignores_zip_metadata(tmp_path):
    paths = [tmp_path / "a.npz", tmp_path / "b.npz"]
    for path, year in zip(paths, (2020, 2026), strict=True):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(zipfile.ZipInfo("array.npy", (year, 1, 1, 0, 0, 0)), b"array")
    assert digest(paths[0]) == digest(paths[1])
    with zipfile.ZipFile(paths[1], "w") as archive:
        archive.writestr("array.npy", b"changed array")
    assert digest(paths[0]) != digest(paths[1])


def test_packaged_reference_is_complete_and_self_consistent():
    reference = json.loads(files("orcs").joinpath("release_returns.json").read_text())
    release = release_manifest()
    assert reference["status"] == "passed"
    assert reference["protocol"] == evaluation_protocol(1024)
    assert reference["release"] == release["revision"]
    assert reference["tasks"].keys() == release["models"].keys()
    for task, result in reference["tasks"].items():
        assert result["identity"]["checkpoint_sha256"] == release["models"][task][
            "checkpoint"]["sha256"]
        means = result["summary"]["run_means"]
        assert len(means) == PROTOCOL["reference_repeats"]
        assert result["summary"] == summarize([[{"return_": mean}] for mean in means])
        assert result["identity"]["case_count"] == 1024 * len(PROTOCOL["seeds"])
        assert "runs" not in result and "cases" not in result["identity"]
    assert reference["source_report_sha256"] == (
        "6edd0b086ac1e653ef740cece0095fb60b52f636d3bee902a79b8e126169563b")


def test_certificate_keeps_measured_statistics_and_provenance(reference):
    report = {"status": "passed", "protocol": evaluation_protocol(1024),
              "release": "release", "provenance": {"packages": {"mjlab": "1.4.0"}},
              "tasks": {"task": reference}}
    before = deepcopy(report)
    result = certificate(report, "raw-report-hash")
    assert result["provenance"] == report["provenance"]
    assert result["tasks"]["task"]["summary"] == reference["summary"]
    assert compare(result["tasks"]["task"], reference)["passed"]
    assert report == before
    report["status"] = "failed"
    with pytest.raises(ValueError, match="failed calibration"):
        certificate(report, "raw-report-hash")


def test_cli_defaults_to_reference_world_count(tmp_path, monkeypatch):
    import orcs.cli.evaluate_release as cli

    class ReachedEvaluation(Exception):
        pass

    def evaluate(task, device, count, package, configure):
        assert count == 1024
        assert package == "orcs" and configure is None
        raise ReachedEvaluation

    monkeypatch.setattr(cli, "provenance", lambda *_: {})
    monkeypatch.setattr(cli, "evaluate", evaluate)
    monkeypatch.setattr(cli.gc, "collect", lambda: None)
    output = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        main([next(iter(release_manifest()["models"])), "--output", str(output)])
    assert exc.value.code == 1
    report = json.loads(output.read_text())
    assert report["protocol"]["num_envs"] == 1024
    assert all(r["error"].startswith("ReachedEvaluation:") for r in report["tasks"].values())


def test_cli_package_selects_manifest_reference_and_checkpoints(tmp_path, monkeypatch):
    """A consumer's release never mixes with ORCS's reference or checkpoints."""
    import orcs.cli.evaluate_release as cli
    import orcs.release

    seen = {"manifest": [], "reference": [], "evaluate": []}
    real_manifest = orcs.release.release_manifest

    def manifest(package="orcs"):
        seen["manifest"].append(package)
        return real_manifest()

    def reference(package):
        seen["reference"].append(package)
        return files("orcs")

    def evaluate(task, device, count, package, configure):
        seen["evaluate"].append(package)
        seen["configure"] = configure
        raise RuntimeError("stop before GPU work")

    monkeypatch.setattr(orcs.release, "release_manifest", manifest)
    monkeypatch.setattr(cli, "files", reference)
    monkeypatch.setattr(cli, "provenance", lambda *_: {})
    monkeypatch.setattr(cli, "evaluate", evaluate)
    monkeypatch.setattr(cli.gc, "collect", lambda: None)
    task = next(iter(real_manifest()["models"]))
    with pytest.raises(SystemExit):
        main([task, "--output", str(tmp_path / "report.json")], package="consumer",
             configure=print)
    assert seen == {"manifest": ["consumer"], "reference": ["consumer"],
                    "evaluate": ["consumer"], "configure": print}
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["provenance"]["configure"] == repr(print)


@pytest.mark.parametrize("size", [2, 6, 8, 9])
def test_larger_batches_preserve_roster_coverage(size):
    roster = [f"case-{i}" for i in range(size)]
    assert world_roster(roster) == (roster, list(range(size)))
    labels, indices = world_roster(roster, 64)
    assert len(labels) == len(indices) == 64
    assert set(labels) == set(roster)
    assert all(label == roster[index] for label, index in zip(labels, indices, strict=True))
    assert max(labels.count(label) for label in roster) - min(
        labels.count(label) for label in roster) <= 1
    with pytest.raises(ValueError, match="cover this task"):
        world_roster(roster, size - 1)


def test_world_count_is_part_of_protocol():
    assert evaluation_protocol() == PROTOCOL
    assert evaluation_protocol(64)["num_envs"] == 64
    assert evaluation_protocol(64) != evaluation_protocol(32)
    assert "num_envs" not in PROTOCOL
    protocol = evaluation_protocol(64)
    protocol["seeds"].clear()
    assert PROTOCOL["seeds"] == [42, 43, 44]


@pytest.mark.parametrize("count", ["0", "-1", "64"])
def test_cli_rejects_invalid_or_unmatched_count_before_gpu_work(count, monkeypatch, capsys):
    import orcs.cli.evaluate_release as cli

    monkeypatch.setattr(cli, "provenance", lambda *_: pytest.fail("GPU work started"))
    with pytest.raises(SystemExit) as exc:
        main(["--num-envs", count])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert ("Reference protocol mismatch" if count == "64" else "must be positive") in error


def test_json_fingerprint_ignores_float_noise(tmp_path):
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    paths[0].write_text('{"half": [0.4, 0.25], "n": 3}')
    paths[1].write_text('{"n": 3, "half": [0.40000000000000006, 0.25]}')
    assert digest(paths[0]) == digest(paths[1])
    paths[1].write_text('{"half": [0.41, 0.25], "n": 3}')
    assert digest(paths[0]) != digest(paths[1])
