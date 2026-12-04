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
| 3 | build | `sync_data.sh` builds it **only if `$BONES_SEED_DIR` is set before it runs**; if it was not (`[ KICK -- ]`), run `orcs-make-bicycle-kick` yourself |

```bash
hf auth login                                     # the HF account that accepted the license
hf download bones-studio/seed g1.tar.gz --repo-type dataset --local-dir ~/bones-seed

export BONES_SEED_DIR=~/bones-seed                # 3a. before sync: it builds the reference too
bash scripts/setup/sync_data.sh
orcs-make-bicycle-kick --source ~/bones-seed/g1.tar.gz   # 3b. sync missed it: same builder, by hand
                                                         #     (--source: the tar, the clip's .csv, or a dir holding either)
play Orcs-BicycleKick-AdaptSuperMimic --agent initial --viewer native   # standing start, nominal serve
train Orcs-BicycleKick-AdaptSuperMimic --env.scene.num-envs 4096        # 1.5k iterations by default
```

```
g1.tar.gz ─stage──► data/boneseed/flip_360_001__A304.csv   only this clip (120 fps, cm, deg); reused on rebuilds
          ─resample 120 → 50 fps (mjlab, CPU), reframe ──► motion.npz      IL, orcs layout       ┐ bicycle_kick_motions/
          ─frozen SuperMimic rollout (nominal) ──────────► metadata.json   strike, legs, serve   ┘ flip_kick/sample0/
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
- The ball's state is analytic in the clip phase, so RSI mid-flight places it in flight (`BicycleKickCommand._reset_task`).

Why a cross (frozen SuperMimic, nominal serve, 128 envs):

| `cross_deg` | 0 (head-on) | 45 | **60** | 75 | 90 |
|---|---|---|---|---|---|
| leg contact | 87% | 83% | **84%** | 73% | 73% |
| free goals | 27% | 4% | **3%** | 3% | 5% |

A head-on ball arrives from the goal side, and the backward leg sweep returns it there.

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
path into the net); shaping is wired but off — enable one at a time, with a theory, via `--env.rewards.<term>.weight`. The frozen base scores ~17 % for free at 4 m, so the sparse term is live from
iteration zero. `aim_miss` is logged either way.

**Budget: 1.5k iterations (row default).** Past ~1.75k the policy regresses while the serve curriculum keeps
widening: at a FIXED spread (0.5, 1024 episodes) model_1500 scores 80 %, model_3000 46 %. First strike body,
model_1500 → 3000 (goals): shin 77 → 71, hand/arm 65 → 12, thigh 50 → 9, foot 4 → 9; 24 balls start missing
the robot. The goal gets rarer, tracking dominates, the adapter drifts back to the flip and forgets its arm and
thigh strikes. 1.5k reproduces the released recipe exactly (serves reach half spread).

## 3. scene

| | |
|---|---|
| ball | FIFA size 5: r 0.11 m, 0.43 kg, `solref (0.04, 0.15)`, priority 1 |
| ball bounce @ 5 ms step | coefficient 0.76 / 0.77 / 0.58 at 3 / 6 / 10 m/s; sinks 1.6–4.2 cm; contact 15–20 ms |
| goal | regulation ×0.7: 5.12 × 1.71 m, net depth 1.4 m, **4 m** behind the start, mouth facing the robot |
| net | four damped box colliders (priority 2: a shot dies in it) + translucent panels and a line mesh |

## 4. frozen base (`--agent initial`), 1024 rollouts

The shipped SuperMimic base is an early (~70k-iteration) checkpoint: it tracks the flip loosely
(legs drift mid-air) and lands it unreliably, so the adapter also learns the landing.

| serve | leg contact | fell (no termination) | median fall |
|---|---|---|---|
| nominal (s = 0) | 77% | 59% | ~1 s after the strike |
| full spread (s = 1) | 66% | 49% | ~1 s after the strike |
| no ball | — | 20% | — |
| AdaptSonic, no ball | — | 100% | before the strike |

Goal distance (goal placed post hoc on the same rollouts; credited = crosses before a fall):

| goal at | 2.5 m | 3 m | 3.5 m | **4 m** | 5 m | 6 m | 7 m |
|---|---|---|---|---|---|---|---|
| in, s = 0 | 31% | 26% | 21% | **17%** | 13% | 10% | 7% |
| credited, s = 0 | 29% | 24% | 21% | **17%** | 12% | 7.5% | 6% |
| credited, s = 1 | 27% | 22% | 19% | **16%** | 11% | 7% | 4% |
| strike → line | 0.5 s | 0.5 s | 0.6 s | **0.7 s** | 0.9 s | 1.1 s | 1.3 s |

4 m: ~1 in 6 free goals (enough positives early, 83 % left to learn), and the ball arrives before the
median fall, so the fall termination (kept: without it the cheapest end state is lying down) costs no credit.
