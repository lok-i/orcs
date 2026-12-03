"""Setup ownership and resolution contracts; no network or GPU."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SETUP = REPO / "scripts/setup"


def test_setup_scripts_parse() -> None:
    for name in (
        "_common.sh",
        "sync_deps.sh",
        "sync_data.sh",
        "perceptive_locomotion.sh",
    ):
        subprocess.run(["bash", "-n", str(SETUP / name)], check=True)


def test_split_sync_help_is_side_effect_free() -> None:
    deps = subprocess.run(
        ["bash", str(SETUP / "sync_deps.sh"), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    data = subprocess.run(
        ["bash", str(SETUP / "sync_data.sh"), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--no-smpl" in deps.stdout
    assert "default: all" in data.stdout
    assert "--no-smpl" in data.stdout


def test_no_smpl_lock_selection_omits_reconstructed_motions() -> None:
    command = (
        f". {SETUP / '_common.sh'}; "
        "lock_rows data/ reconstructed_motions"
    )
    result = subprocess.run(
        ["bash", "-c", command],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "retargeted_motions|" in result.stdout
    assert result.stdout.strip().endswith("|1")
    assert "reconstructed_motions|" not in result.stdout


def test_no_smpl_enables_sparse_sync_but_full_mode_can_disable_it() -> None:
    data = (SETUP / "sync_data.sh").read_text()
    common = (SETUP / "_common.sh").read_text()

    assert "lean_sparse=$((1 - WITH_SMPL))" in data
    assert 'sync_rows "$rows" "$lean_sparse"' in data
    assert "sparse-checkout set --no-cone" in common
    assert "sparse-checkout disable" in common
    assert "lfs pull" in common
    assert '-I "$include"' in common


def test_install_resolves_editables_once_with_owner_constraints(tmp_path):
    helper = tmp_path / "helper.py"
    helper.write_text("")
    capture = tmp_path / "install.json"
    installer = tmp_path / "installer.py"
    installer.write_text(
        "import json, sys; from pathlib import Path; "
        f"Path({str(capture)!r}).write_text(json.dumps(sys.argv[1:]))"
    )
    command = (
        f'. "{SETUP / "_common.sh"}"; '
        f'REPO_ROOT="{tmp_path}"; LOCK_HELPER="{helper}"; '
        f'export PATH="{Path(sys.executable).parent}:$PATH"; '
        f'VIRTUAL_ENV="{tmp_path / ".venv"}"; '
        f'PIP_CMD=("{sys.executable}" "{installer}"); '
        'install_code dev "fork|unused|sha|dependencies/fork|1|0|0"'
    )
    subprocess.run(["bash", "-ec", command], check=True)
    args = json.loads(capture.read_text())
    assert args.count("install") == 1
    assert args[args.index("--constraint") + 1] == str(tmp_path / "requirements.lock")
    assert args.count("-e") == 2
    assert str(tmp_path / "dependencies/fork") in args
    assert "--no-deps" not in args


def test_legacy_bindings_fail_before_installer(tmp_path):
    scripts = tmp_path / "scripts/setup"
    shutil.copytree(SETUP, scripts)
    (tmp_path / "deps.lock").write_text("{}")
    (tmp_path / ".python-version").write_text("3.12")
    venv = tmp_path / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("test environment")
    (venv / "bin/python").symlink_to(sys.executable)
    dist = tmp_path / "mujoco-3.8.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: mujoco\nVersion: 3.8.1\n")
    result = subprocess.run(
        ["bash", str(scripts / "sync_deps.sh")],
        env=dict(os.environ, VIRTUAL_ENV=str(venv), PYTHONPATH=str(tmp_path)),
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "Legacy mujoco 3.x overlaps" in result.stderr
    assert not (tmp_path / "dependencies").exists()


def test_sync_rejects_unrelated_active_environment(tmp_path) -> None:
    other = tmp_path / "other-env"
    other.mkdir()
    sentinel = other / "pyvenv.cfg"
    sentinel.write_text("unrelated environment\n")
    result = subprocess.run(
        ["bash", str(SETUP / "sync_deps.sh")],
        env=dict(os.environ, VIRTUAL_ENV=str(other)),
        capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert "another environment is active" in result.stdout
    assert "[ FETCH" not in result.stdout
    assert sentinel.read_text() == "unrelated environment\n"


def test_perloco_setup_keeps_only_body_models_not_grail_code() -> None:
    body = (SETUP / "perceptive_locomotion.sh").read_text()
    assert "github.com/NVlabs/GRAIL" not in body
    assert 'for model in NEUTRAL MALE FEMALE' in body
    assert 'SMPLX_${model}.npz' in body


def test_perloco_datasets_are_pinned_to_a_revision() -> None:
    body = (SETUP / "perceptive_locomotion.sh").read_text()
    for name in ("OMNI_REV", "GRAIL_REV"):
        assert re.search(rf"^{name}=[0-9a-f]{{40}}$", body, re.M), name
        assert f'"${name}"' in body
    assert 'checkout --detach "$rev"' in body
