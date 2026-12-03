"""ORCS discovery is a contract: never raises, and says why a task is missing.

The one property every downstream consumer depends on. Needs no GPU; needs no
data either — a checkout with nothing staged must pass this, with SKIP_REASON
carrying the explanation instead of a traceback.
"""

from __future__ import annotations

import pytest

orcs = pytest.importorskip("orcs")

from mjlab.tasks.registry import list_tasks  # noqa: E402

TASK_MODULES = (orcs.tasks.dodge, orcs.tasks.bicycle_kick, orcs.tasks.uolm, orcs.tasks.perloco)


def test_import_is_silent_about_failure():
    """Whatever is or is not staged, importing worked. (Reaching this line at
    all is the assertion; the import happened at module load.)"""
    assert orcs.__doc__


@pytest.mark.parametrize("mod", TASK_MODULES, ids=lambda m: m.__name__)
def test_skip_reason_is_a_mapping(mod):
    """A dict, not a last-failure string — one unstaged dataset must not hide
    the other three tasks' reasons."""
    assert isinstance(mod.SKIP_REASON, dict)
    assert all(isinstance(k, str) and isinstance(v, str)
               for k, v in mod.SKIP_REASON.items())


@pytest.mark.parametrize("mod", TASK_MODULES, ids=lambda m: m.__name__)
def test_registered_and_skipped_partition_the_table(mod):
    """Every declared task either registered or has a reason. No third state."""
    declared = {row[0] for row in mod._TASKS}
    registered = set(list_tasks())
    for task_id in declared:
        assert (task_id in registered) ^ (task_id in mod.SKIP_REASON), task_id


@pytest.mark.parametrize("mod", TASK_MODULES, ids=lambda m: m.__name__)
def test_adapter_rows_name_one_base(mod):
    """`…-Adapt<Base>…` id, actor class and env profile all name the same frozen
    base. Both bases read the same obs shapes, so a mispaired row never crashes."""
    import inspect

    from orcs.core.bases import BASES

    for task_id, env_cfg, agent_cfg in mod._TASKS:
        token = next((t for t in task_id.split("-") if t.startswith("Adapt")), None)
        if token is None:
            continue
        base = token.removeprefix("Adapt").lower()
        assert agent_cfg().actor["class_name"] == BASES[base].model, task_id
        agent = inspect.signature(env_cfg).parameters.get("agent")  # -Smpl: none, SONIC-only
        assert (agent.default if agent else "sonic") == base, task_id


@pytest.mark.parametrize("mod", TASK_MODULES, ids=lambda m: m.__name__)
def test_adapter_siblings_explore_alike(mod):
    """`…-Adapt<Base>` rows of one task explore with the same per-joint sigma, as the
    base model resolves it, so a sibling pair ablates the frozen base alone."""
    from rsl_rl.models.sonic_base_model import _std_multiplier

    from orcs.core.bases import action_std

    sigma: dict[str, dict[str, dict[str, float]]] = {}
    for task_id, _, agent_cfg in mod._TASKS:
        parts = task_id.split("-")
        token = next((t for t in parts if t.startswith("Adapt")), None)
        if token is None:
            continue
        base = token.removeprefix("Adapt").lower()
        band = action_std(base)
        mult = _std_multiplier(agent_cfg().actor.get("std_scale", 1.0), list(band), len(band))
        pair = "-".join("*" if t == token else t for t in parts)
        sigma.setdefault(pair, {})[base] = {
            j: s * m for (j, s), m in zip(band.items(), mult.tolist(), strict=True)}
    pairs = {k: v for k, v in sigma.items() if len(v) > 1}
    assert pairs, "no Adapt<Base> sibling rows to compare"
    for pair, by_base in pairs.items():
        ref, *rest = by_base.values()
        for other in rest:
            assert other == pytest.approx(ref, rel=1e-6), pair


def test_top_level_skip_reasons_aggregate_every_task_module():
    expected = {
        task_id: reason
        for module in TASK_MODULES
        for task_id, reason in module.SKIP_REASON.items()
    }
    assert orcs.SKIP_REASON == expected


def test_missing_optional_data_skips_only_its_task_row(monkeypatch):
    from orcs.core import registry

    registered: list[str] = []
    monkeypatch.setattr(
        registry,
        "register_mjlab_task",
        lambda **kwargs: registered.append(kwargs["task_id"]),
    )

    def missing(*, play: bool = False):
        del play
        raise FileNotFoundError("optional reconstructed motions are absent")

    def ready(*, play: bool = False):
        return {"play": play}

    skipped = registry.register_all(
        (
            ("Orcs-Missing", missing, lambda: object()),
            ("Orcs-Ready", ready, lambda: object()),
        )
    )

    assert registered == ["Orcs-Ready"]
    assert skipped == {
        "Orcs-Missing": (
            "FileNotFoundError: optional reconstructed motions are absent"
        )
    }


def test_agents_live_only_in_core():
    """docs/ethos.md: a task picks an agent, it never declares PPO. A second
    definition of PPO is the drift this repo keeps re-litigating."""
    from pathlib import Path
    tasks = Path(orcs.__file__).parent / "tasks"
    assert not list(tasks.rglob("rl_cfg.py"))
