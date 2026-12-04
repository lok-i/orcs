"""BicycleKick setup contract: no clip -> the fix, not a traceback; a half-built reference skips."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from orcs.cli import make_bicycle_kick_reference as bk
from orcs.tasks.bicycle_kick import env_cfg


def test_missing_clip_names_the_fix(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["orcs-make-bicycle-kick", "--source", str(tmp_path / "absent.csv"),
                                      "--out", str(tmp_path / "ref")])
    with pytest.raises(SystemExit, match="g1.tar.gz"):
        bk.main()


def test_half_built_reference_skips(tmp_path, monkeypatch):
    sample = tmp_path / "flip_kick" / "sample0"
    sample.mkdir(parents=True)
    np.savez(sample / "motion.npz", fps=np.array([50]))
    monkeypatch.setattr(env_cfg, "bicycle_kick_root", lambda: str(tmp_path / "flip_kick"))
    env_cfg._resolve.cache_clear()
    with pytest.raises(FileNotFoundError, match="metadata.json"):
        env_cfg._resolve()
    (sample / "metadata.json").write_text("{}")
    env_cfg._resolve.cache_clear()
    assert env_cfg._resolve()[1].endswith("motion.npz")
    env_cfg._resolve.cache_clear()
