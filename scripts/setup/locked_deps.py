"""Apply reviewed source patches and verify editable installs from a consumer lock.

Standard library only: this also runs before ORCS and its dependencies are installed.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import os
import subprocess
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlparse


def git(repo: Path, *args: str, input: bytes | None = None, env=None) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args], input=input, env=env)


def patch_record(repo: Path) -> Path:
    path = Path(git(repo, "rev-parse", "--git-path", "consumer-source.patch").decode().strip())
    return path if path.is_absolute() else repo / path


def remove_owned_patch(repo: Path) -> None:
    record = patch_record(repo)
    if not record.exists():
        # A freshly initialized dependency has no HEAD yet.
        if git(repo, "status", "--porcelain", "--untracked-files=no"):
            raise RuntimeError(f"Unreviewed edits in {repo}; refusing to replace them.")
        return
    diff = git(repo, "diff", "--binary", "HEAD")
    if git(repo, "diff", "--cached", "--ita-invisible-in-index"):
        raise RuntimeError(f"Unreviewed edits in {repo}; refusing to replace them.")
    if not diff:
        record.unlink()
        return
    if diff != record.read_bytes():
        raise RuntimeError(f"Unreviewed edits in {repo}; refusing to replace them.")
    git(repo, "apply", "--reverse", "-", input=diff)
    record.unlink()


def composed_patch(repo: Path, patches: list[Path]) -> bytes:
    """Resolve ordered patches against HEAD without touching the user's index."""
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        git(repo, "read-tree", "HEAD", env=env)
        for patch in patches:
            git(repo, "apply", "--cached", "-", input=patch.read_bytes(), env=env)
        return git(repo, "diff", "--cached", "--binary", "HEAD", env=env)


def apply_patches(root: Path, lock: dict, *, check: bool = False) -> None:
    for row in lock.values():
        patches = row.get("patches", [])
        if not row.get("pip_install") and not patches:
            continue
        repo = root / row["path"]
        if not patches and not patch_record(repo).exists():
            continue
        expected = composed_patch(repo, [root / path for path in patches])
        actual = git(repo, "diff", "--binary", "HEAD")
        if git(repo, "diff", "--cached", "--ita-invisible-in-index"):
            raise RuntimeError(f"Unreviewed edits in {repo}; refusing to replace them.")
        if actual == expected:
            if not check:
                patch_record(repo).write_bytes(expected)
            print(f"[PATCH OK] {row['path']}")
            continue
        if check:
            raise RuntimeError(f"{repo} does not match its reviewed source patch.")
        remove_owned_patch(repo)
        if not expected:
            continue
        git(repo, "apply", "--check", "-", input=expected)
        git(repo, "apply", "-", input=expected)
        paths = [os.fsdecode(row.split(b"\t", 2)[2]) for row in
                 git(repo, "apply", "--numstat", "-z", "-", input=expected).split(b"\0") if row]
        new = git(repo, "ls-files", "--others", "-z", "--", *paths).split(b"\0")
        if any(new):
            git(repo, "add", "--intent-to-add", "--", *(os.fsdecode(p) for p in new if p))
        if git(repo, "diff", "--binary", "HEAD") != expected:
            raise RuntimeError(f"Applied patch differs from the reviewed diff: {repo}")
        patch_record(repo).write_bytes(expected)
        print(f"[PATCHED ] {row['path']}")


def check_environment() -> None:
    """Reject overlapping legacy bindings before an installer can replace files."""
    try:
        legacy = metadata.version("mujoco")
    except metadata.PackageNotFoundError:
        return
    if legacy.startswith("3."):
        raise RuntimeError("Legacy mujoco 3.x overlaps mujoco-core. Use a fresh project environment.")


def check_installs(root: Path, lock: dict) -> None:
    check_environment()
    for line in (root / "requirements.lock").read_text().splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        name, version = (part.strip() for part in line.split("==", 1))
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue  # Unselected optional extras need not be installed.
        if installed != version:
            raise RuntimeError(f"{name} {installed} differs from requirements.lock ({version})")
    paths = [root, *(root / r["path"] for r in lock.values() if r.get("pip_install"))]
    for path in paths:
        project = tomllib.loads((path / "pyproject.toml").read_text())["project"]
        name = project["name"]
        dist = metadata.distribution(name)
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
        installed = Path(unquote(urlparse(origin.get("url", "")).path))
        if not origin.get("dir_info", {}).get("editable") or installed.resolve() != path.resolve():
            raise RuntimeError(f"{name} is not the editable checkout at {path}")
        if dist.version != project["version"]:
            raise RuntimeError(f"{name} metadata is stale; rerun sync_deps.sh")
        print(f"[IMPORT  ] {name} {dist.version}: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(
        "patch", "check-patches", "before-checkout", "check-install", "check-environment",
    ))
    parser.add_argument("root", type=Path)
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    root = args.root.resolve()
    lock = json.loads((root / "deps.lock").read_text())
    if args.action == "check-environment":
        check_environment()
    elif args.action == "before-checkout":
        remove_owned_patch(root / lock[args.name]["path"])
    elif args.action == "check-install":
        check_installs(root, lock)
    else:
        apply_patches(root, lock, check=args.action == "check-patches")


if __name__ == "__main__":
    main()
