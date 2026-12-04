"""BicycleKick setup contract: the builder stages exactly one clip from a user's BONES-SEED copy."""

from __future__ import annotations

import tarfile

import pytest

from orcs.cli import make_bicycle_kick_reference as bk

CLIP = f"{bk.CLIP}.csv"


@pytest.fixture
def stage_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(bk, "STAGE", tmp_path / "boneseed")
    monkeypatch.delenv("BONES_SEED_DIR", raising=False)
    return tmp_path / "boneseed"


def _release(root, body: bytes = b"Frame\n0\n"):
    """A stand-in for the release layout: g1/csv/<date>/<clip>.csv, its mirror, a neighbour."""
    for name in (CLIP, f"{bk.CLIP}_M.csv", "other.csv"):
        f = root / "g1/csv/230324" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(body if name == CLIP else b"not it\n")
    return root


@pytest.mark.parametrize("form", ["tar", "dir", "csv", "dir_with_tar"])
def test_stage_takes_only_the_clip(tmp_path, stage_dir, form):
    rel = _release(tmp_path / "rel")
    tgz = tmp_path / "pkg" / "g1.tar.gz"
    tgz.parent.mkdir()
    with tarfile.open(tgz, "w:gz") as t:
        t.add(rel / "g1", arcname="g1")
    src = {"tar": tgz, "dir": rel, "csv": rel / "g1/csv/230324" / CLIP, "dir_with_tar": tgz.parent}[form]

    assert bk.stage(str(src)) == stage_dir / CLIP
    assert [p.name for p in stage_dir.iterdir()] == [CLIP]
    assert (stage_dir / CLIP).read_bytes() == b"Frame\n0\n"


def test_staged_clip_wins_without_source(tmp_path, stage_dir, monkeypatch):
    stage_dir.mkdir()
    (stage_dir / CLIP).write_bytes(b"staged")
    monkeypatch.setenv("BONES_SEED_DIR", str(tmp_path / "nowhere"))
    assert bk.stage(None).read_bytes() == b"staged"


def test_env_then_explicit_failure(tmp_path, stage_dir, monkeypatch):
    with pytest.raises(SystemExit, match="BONES_SEED_DIR"):
        bk.stage(None)
    monkeypatch.setenv("BONES_SEED_DIR", str(_release(tmp_path / "rel")))
    assert bk.stage(None).read_bytes() == b"Frame\n0\n"
    with pytest.raises(SystemExit, match="neither"):
        bk.stage(str(tmp_path / "empty"))
