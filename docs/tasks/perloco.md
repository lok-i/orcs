# perceptive locomotion

PerLoco pairs each privileged motion with its terrain tile. The AdaptSonic
policy receives a terrain height scan; the frozen SONIC base and motion command
remain shared with the other ORCS tasks.

## prerequisites

Complete the root [installation](../../readme.md#setup) with the `perloco,smpl` extras
inside an active Python 3.11 environment. You also need Git LFS and enough disk
space for the selected source data.

GRAIL SMPL staging requires the licensed **SMPL-X v1.1 NPZ** release. Register
at [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de), download
`SMPL-X v1.1 (NPZ+PKL)`, and keep `SMPLX_NEUTRAL.npz` ready. The setup script
will print the exact destination and pause until the file exists — or, with your
login in `SMPLX_USER` / `SMPLX_PASS`, download it for you. Stage the
male and female `.npz` alongside it: reconstructed UOLM staging wants SMPL-H
(`ORCS_SMPLH_DIR`, `smplh/SMPLH_*.pkl`) and falls back to `SMPLX_MALE.npz`.
The default SMPL-X root is `$ORCS_DEPS_ROOT/body_models`; no GRAIL code checkout
is required. `ORCS_SMPLX_DIR` overrides it.

## fetch and stage GRAIL

From the ORCS repository root:

```bash
bash scripts/setup/perceptive_locomotion.sh --sources grail
```

The command is idempotent and resumable. It:

1. downloads only the GRAIL curb families named by the packaged roster;
2. downloads `SMPLX_NEUTRAL.npz` if `SMPLX_USER`/`SMPLX_PASS` are set, else waits
   for it at the printed path (SMPL only);
3. stages terrain, robot motion, and SMPL motion under
   `$ORCS_DATA_ROOT/terrain_motions/grail`.

The current roster stages 63 clips over 8 curb tiles. Source selection lives in
`src/orcs/tasks/perloco/rosters/grail.toml`; the same roster controls download,
staging, retargeting, and runtime sampling.

To fetch both supported PerLoco datasets instead:

```bash
bash scripts/setup/perceptive_locomotion.sh
```

Use `--no-smpl` when you do not need the `-Smpl` task; it also skips GRAIL's
`recon/` data and the licensed body-model gate. Run
`bash scripts/setup/perceptive_locomotion.sh --help` for fetch-only,
stage-only, and non-interactive options.

## verify the staged task

```bash
python -c "import mjlab, orcs; print(orcs.tasks.perloco.SKIP_REASON)"
play Orcs-PerLoco-Grail-AdaptSonic --agent initial --viewer native
```

`SKIP_REASON == {}` means every staged PerLoco task that has its required data
registered successfully. Before kinematic retargeting, a skip reason for the
`-Smpl` task is expected because `seed_state.npz` does not exist yet.

Inspect terrain-motion alignment in the browser viewer:

```bash
orcs-view-terrain --source grail
# opens http://localhost:8080
```

## train

```bash
train Orcs-PerLoco-Grail-AdaptSonic --env.scene.num-envs 4096
train Orcs-PerLoco-OmRe-AdaptSonic --env.scene.num-envs 4096
```

For SMPL point tracking and seed-backed RSI, continue with
[SMPL retargeting](../smpl_retargeting.md).

## EgoHTR outdoor crops

```bash
orcs-egohtr stage --clips 03
play Orcs-PerLoco-EgoHtr-AdaptSonic --agent initial --viewer viser
train Orcs-PerLoco-EgoHtr-AdaptSonic --env.scene.num-envs 512
```

- Same PerLoco agent, observations, actions and rewards; precomputed convex terrain.
- Default roster: 03. `stage --clips 03 04 05 06` exports a list and prints its
  roster; set `ORCS_EGOHTR_ROSTER` to that path for both training and playback.
- No UMR or licensed human model is required to consume staged EgoHTR data.
- Preparation, alternate roots and caveats: [EgoHTR](../ego_htr.md#play-and-train).

## troubleshooting

- `No module named pxr` or `smplx`: rerun `scripts/setup/sync_deps.sh` (without
  `--no-smpl`) so the tooling and pinned `rsl_rl` fork are installed in the
  final install.
- An LFS pointer is being parsed as data: install Git LFS and rerun the setup
  script; do not run an unscoped `git lfs pull` in the full GRAIL dataset.
- A task is absent: read `orcs.tasks.perloco.SKIP_REASON`; registration skips
  missing datasets instead of making `import orcs` fail.
