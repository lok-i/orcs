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

_TASKS = (
    ("Orcs-BicycleKick-AdaptSonic",
     bicycle_kick_env_cfg,
     partial(adapt_sonic_agent_cfg, "orcs_bicycle_kick")),
    ("Orcs-BicycleKick-AdaptSuperMimic",
     partial(bicycle_kick_env_cfg, agent="supermimic"),
     partial(adapt_supermimic_agent_cfg, "orcs_bicycle_kick_supermimic")),
)

SKIP_REASON: dict[str, str] = register_all(_TASKS)
"""{task_id: why it could not register}. Empty when every task registered."""
