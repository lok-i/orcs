# SuperMimic base

[SuperMimic](https://supermimic.github.io) is the second frozen WBC base, next to SONIC: one row in
`core/bases.py`, one agent in `core/rl.py`.

```
task row  ──env──▶  PROFILES["supermimic"]   (mocke.supermimic.profile: obs/action contract)
          ──agent─▶ adapt_supermimic_agent_cfg
                      = adapt_agent_cfg(base="supermimic", explore_like="sonic")
                      └▶ SuperMimicWithAdapterModel (rsl_rl) + actor_ported.pt (mocke)
```

| rows | `Orcs-{Uolm,Dodge,BicycleKick}-AdaptSuperMimic`, `Orcs-PerLoco-{OmRe,Grail,EgoHtr}-AdaptSuperMimic` |
|---|---|
| not supported | `-Smpl` rows (SONIC-only SMPL encoder) |
| `--agent initial` | bit-exact frozen SuperMimic (zero-init LoRA) |

## SONIC vs SuperMimic: what is held equal

| # | knob | rule |
|---|---|---|
| 1 | exploration σ | `explore_like="sonic"`: per-joint σ rescaled to SONIC's band, so both bases explore with the same noise |
| 2 | LoRA rank | keep `rank < min(in, out)` on every adapted layer, or rsl_rl falls back to a full-rank delta at scale α (it warns) |
| 3 | capacity | equal rank ≠ equal capacity (table below) |
| 4 | everything else | env, rewards, PPO, rank/α, iterations, seed: identical; only the base changes |

| base | adapted layers | LoRA params @ r16 |
|---|---|---|
| SONIC | 7 | ~230k |
| SuperMimic | 5 | ~124k |
