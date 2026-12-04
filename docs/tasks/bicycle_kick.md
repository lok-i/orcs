# bicycle kick

One BONES-SEED backflip, plus a ball served onto a leg mid-flip. Contact is (almost) free;
**steering the ball into the net, and landing, is LoRA's job**. Nothing in the serve looks at the goal.

## setup

The reference is one BONES-SEED clip, and BONES-SEED is licensed per user: orcs never ships it, so get your
own access. Until the reference exists, both `Orcs-BicycleKick-*` rows skip registration
(`orcs.tasks.bicycle_kick.SKIP_REASON`).

| # | step | how |
|---|---|---|
| 1 | access | accept the [license](https://bones.studio/info/seed-license) on [bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed): academic (non-profit) or startup (< $1M revenue); anyone else asks licensing@bones.studio |
| 2 | download | the G1 archive only: `g1.tar.gz`, 23.5 GB (the SOMA archives are not needed) |
| 3 | place | extract ONE clip, `flip_360_001__A304.csv`, into `data/boneseed/` |
| 4 | build | `sync_data.sh` builds the reference when the clip is in place; else run `orcs-make-bicycle-kick` |

```bash
hf auth login                                     # the HF account that accepted the license
hf download bones-studio/seed g1.tar.gz --repo-type dataset --local-dir ~/bones-seed
mkdir -p data/boneseed && tar -xzOf ~/bones-seed/g1.tar.gz --wildcards --occurrence=1 \
    '*/flip_360_001__A304.csv' > data/boneseed/flip_360_001__A304.csv
orcs-make-bicycle-kick                            # or: bash scripts/setup/sync_data.sh
play Orcs-BicycleKick-AdaptSuperMimic --agent release --viewer native   # the released policy
play Orcs-BicycleKick-AdaptSuperMimic --agent initial --viewer native   # frozen base (an early SuperMimic checkpoint)
train Orcs-BicycleKick-AdaptSuperMimic --env.scene.num-envs 4096        # 1.5k iterations by default
```

```
data/boneseed/flip_360_001__A304.csv   (120 fps, cm, deg)
  ─resample 120 → 50 fps (mjlab, CPU), reframe ──► motion.npz      IL, orcs layout       ┐ bicycle_kick_motions/
  ─STRIKE (pinned in code) ───────────────────────► metadata.json   strike, legs, serve   ┘ flip_kick/sample0/
```

Everything under `data/boneseed/` and `bicycle_kick_motions/` is BONES-SEED-derived: keep it on your machine.

## 1. serve: an arrival state, release derived

| | sampled at curriculum scale s ∈ [0, 1] |
|---|---|
| aim p_a | point on a random leg's knee->foot segment at t*  + lateral ±0.25 s, vertical ±0.15 s |
| arrival t_a | t* ± 0.06 s |
| velocity v_in | horizontal 3–6 m/s, bearing = **cross** 60° off head-on from the struck leg's outside ± 45° s, descent 10–50° |
| release | on the equipotential band z_s ∈ [0.8, 1.2] m: τ from z_s = z_a − v_z τ − gτ²/2,  p_s = p_a − v_in τ − ½gτ² ẑ |

- s ramps 0 → 1 over 3000 policy updates (`serve.curriculum_iterations`); play holds s = 0.
- t* and the leg segments are `STRIKE` (`orcs-make-bicycle-kick`): read once off a frozen-SuperMimic rollout
  and pinned, since that rollout tips between frames by machine. `--derive` re-reads it when the base changes.
- The ball's state is analytic in the clip phase, so RSI mid-flight places it in flight (`BicycleKickCommand._reset_task`).

A cross, not head-on: a head-on ball arrives from the goal side, and the backward leg sweep returns it there.

## 2. MDP

| slot | contents |
|---|---|
| reference | `flip_kick`, one clip, RSI over [0, strike], episode 5 s |
| augmentation (24) | ball pos/vel (6), goal pos (3), root state (9), twist cmd (6): keep adapter rank < 24 |
| critic | + tracking ref, proprio, `strike_phase` (time to arrival, touched, released, scored), reward vector |
| terminations | fell (pelvis/torso/shoulders/head), time-out; the ball never ends an episode |

| reward | weight | form |
|---|---|---|
| tracking (UOLM set) | ×0.5 | keeps the flip and its landing |
| `goal_scored` | 10.0 | once, when the ball is wholly behind the line inside the net |
| `leg_ball_proximity` | **0** (off) | before contact, ±0.3 s of arrival: exp(−max(d − 0.16, 0)²/0.3²), d = ball to nearer knee–ankle segment |
| `ball_aim` | **0** (off) | once at release: exp(−miss²/1 m²), miss = free-flight crossing of the mouth plane vs the mouth; flat (miss 5 m) for balls not heading to it |
| action rate, joint limits | −0.1, −1.0 | orcs pair |

Simple on purpose: no ball reference (pre-contact it is ballistic, post-contact any reference would be a designed
path into the net); shaping is wired but off — enable one at a time, with a theory, via `--env.rewards.<term>.weight`.
`aim_miss` is logged either way.

## 3. scene

| | |
|---|---|
| ball | FIFA size 5: r 0.11 m, 0.43 kg, `solref (0.04, 0.15)`, priority 1 |
| goal | regulation ×0.7: 5.12 × 1.71 m, net depth 1.4 m, **4 m** behind the start, mouth facing the robot |
| net | four damped box colliders (priority 2: a shot dies in it) + translucent panels and a line mesh |
