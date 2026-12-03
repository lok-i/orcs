"""Register the BicycleKick task with mjlab (soccer's overhead kick, off a backflip).

  Orcs-BicycleKick-AdaptSonic         frozen SONIC + LoRA: backflip, meet a served ball, score
  Orcs-BicycleKick-AdaptSuperMimic    the same over the frozen SuperMimic base

One reference (a BONES-SEED backflip, `orcs-make-bicycle-kick`), so no `<Source>` slot.
The pair ablates the base alone: SuperMimic lands this flip, SONIC does not.
Absent reference -> SKIPPED, never raised:

    python -c "import mjlab, orcs; print(orcs.tasks.bicycle_kick.SKIP_REASON)"
"""

from functools import partial

from orcs.core.registry import register_all
from orcs.core.rl import adapt_sonic_agent_cfg, adapt_supermimic_agent_cfg
from orcs.tasks.bicycle_kick.env_cfg import bicycle_kick_env_cfg

MAX_ITERATIONS = 1500
"""The policy peaks by ~1-1.75k and then REGRESSES while the serve curriculum keeps widening (3000):
fixed spread 0.5, 1024 episodes — model_1500 80 % goals, model_3000 46 %. The goal gets rarer, tracking
dominates, the adapter drifts back to the flip and its arm/thigh strikes are forgotten. 1.5k reproduces the
released checkpoint exactly (serves reach half spread)."""


def _agent(make, experiment: str):
    def cfg():
        c = make(experiment)
        c.max_iterations = MAX_ITERATIONS
        return c
    return cfg


_TASKS = (
    ("Orcs-BicycleKick-AdaptSonic",
     bicycle_kick_env_cfg,
     _agent(adapt_sonic_agent_cfg, "orcs_bicycle_kick")),
    ("Orcs-BicycleKick-AdaptSuperMimic",
     partial(bicycle_kick_env_cfg, agent="supermimic"),
     _agent(adapt_supermimic_agent_cfg, "orcs_bicycle_kick_supermimic")),
)

SKIP_REASON: dict[str, str] = register_all(_TASKS)
"""{task_id: why it could not register}. Empty when every task registered."""
