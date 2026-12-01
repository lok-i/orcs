"""Frozen WBC bases — one row each: mocke env contract, rsl_rl adapter, ported ckpt.

Env factories key `PROFILES` on their `agent`; the agent zoo (`orcs.core.rl`) keys
`BASES` on `base`. A new base is one row here. See docs/ethos.md §3.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType

from mocke import PRETRAINED_DIR
from mocke.sonic import profile as sonic
from mocke.supermimic import profile as supermimic

__all__ = ["Base", "BASES", "PROFILES", "SONIC_CKPT", "SMPL_CKPT", "SUPERMIMIC_CKPT"]

SONIC_CKPT = str(PRETRAINED_DIR / "sonic/last_ported.pt")
# untracked — regenerate: python scripts/port_sonic_checkpoint.py --smpl (in mocke)
SMPL_CKPT = str(PRETRAINED_DIR / "sonic/smpl_ported.pt")
SUPERMIMIC_CKPT = str(PRETRAINED_DIR / "supermimic/actor_ported.pt")


@dataclass(frozen=True)
class Base:
    profile: ModuleType  # mocke contract: policy + tokenizer streams, robot, action
    model: str  # rsl_rl adapter over the frozen base
    checkpoint: str  # ported frozen base


BASES: dict[str, Base] = {
    "sonic": Base(sonic, "rsl_rl.models.SonicWithAdapterModel", SONIC_CKPT),
    "supermimic": Base(supermimic, "rsl_rl.models.SuperMimicWithAdapterModel", SUPERMIMIC_CKPT),
}

PROFILES: dict[str, ModuleType] = {k: b.profile for k, b in BASES.items()} | {"tara": sonic}
"""Env contract per env-factory `agent`. TaRa rides SONIC's body, so against
AdaptSonic only the actor differs."""
