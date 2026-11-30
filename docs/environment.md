# environment variables

Normal setup needs no `ORCS_*` overrides. Set overrides before launching Python.

## runtime

Data and dependencies belong to the consumer when ORCS is vendored, the checkout when standalone, or `$XDG_DATA_HOME/orcs` for a wheel install.

| variable | default / purpose |
|---|---|
| `ORCS_ROOT` | Explicit runtime root; otherwise the ORCS checkout or `~/.local/share/orcs`. |
| `ORCS_DATA_ROOT` | `<owner>/data`; staged motions and terrain. |
| `ORCS_DEPS_ROOT` | `<owner>/dependencies`; runtime dependency/data lookup. |
| `ORCS_ASSETS_SOURCE` | Auto-discovered asset source tree; must contain `g1/meshes`. |
| `ORCS_SMPLX_DIR` | `<deps>/body_models`; root containing `smplx/SMPLX_*.npz`, with a legacy GRAIL fallback. |
| `ORCS_SMPLH_DIR` | Preferred root containing `smplh/`; otherwise `<deps>/body_models`, then compatible SMPL-X models. |
| `ORCS_RELEASE_ROOT` | `$XDG_CACHE_HOME/orcs/releases` or `~/.cache/orcs/releases`; checkpoint revision is appended. |
| `ORCS_EGOHTR_ROOT` | `<data>/terrain_motions/egohtr`; alternate staged EgoHTR export. |
| `ORCS_EGOHTR_ROSTER` | Packaged 03/05 selection; alternate roster TOML, used for both train and play. |
| `ORCS_NCCDMAX` | CCD workspace rows per world: 64 normally, 128 for EgoHTR; overrides the fallback, while explicit `sim.nccdmax` wins. |
| `ORCS_SKIP_DEP_CHECK` | Unset: check shared dependency revisions. Any nonempty value skips the advisory check, including `0`. |

Explicit EgoHTR factory arguments override its environment variables. Runtime path overrides do not relocate Git checkout destinations in `deps.lock`.

## setup

| variable | default / purpose |
|---|---|
| `LFS_JOBS` | `8`; concurrent Git LFS transfers. |
| `LFS_GOMAXPROCS` | `4`; Git LFS CPU concurrency. |
| `LFS_RETRIES` | `3`; maximum transfer attempts. |
| `SMPLX_USER`, `SMPLX_PASS` | Optional registered SMPL-X credentials; otherwise setup requests local model files. |
| `SMPLX_URL` | Official SMPL-X v1.1 download endpoint; optional mirror override. |
| `PYTHON` | Interpreter for the release-download/editor helper scripts; defaults to `python3` / `python` respectively. |
| `VIRTUAL_ENV` | Setup accepts only its own `.venv`; deactivate another environment first. |

## platform and dependencies

| variable | purpose |
|---|---|
| `XDG_DATA_HOME` | Wheel runtime storage; default `~/.local/share`. |
| `XDG_CACHE_HOME` | Release-cache parent; default `~/.cache`. |
| `DISPLAY`, `WAYLAND_DISPLAY` | Native display availability for automatic viewer selection. |
| `MUJOCO_GL` | MuJoCo rendering backend; reports default to `egl`, and UMR subprocesses force `egl`. |
| `MPLCONFIGDIR` | Matplotlib cache; diagnostics/UMR default to `/tmp/orcs-egohtr-mpl`. |
| `WARP_CACHE_PATH` | Warp kernel cache; the synthetic memory probe defaults to `/tmp/orcs-egohtr-warp`. |
| `CUDA_VISIBLE_DEVICES` | Visible GPUs, consumed by mjlab's training launcher. |
| `WANDB_USERNAME` | W&B entity/team override read by the retained rsl_rl fork. |
| `WANDB_API_KEY`, `WANDB_MODE` | W&B SDK authentication and online/offline mode. |
| `HF_TOKEN`, `HF_HOME` | Hugging Face SDK authentication/cache for optional EgoHTR remote inputs. |
| `NEPTUNE_USERNAME`, `NEPTUNE_API_TOKEN` | Required only when selecting the optional Neptune logger. |
| `LOCAL_RANK`, `RANK`, `WORLD_SIZE` | Distributed worker identity; supplied by the launcher. |
| `TORCHRUNX_LOG_DIR` | Distributed logs; mjlab defaults it to the run's `torchrunx` directory. |

Helpers manage `PATH`, `PYTHONPATH`, `GIT_INDEX_FILE`, `GIT_LFS_SKIP_SMUDGE` and `GOMAXPROCS` internally. UMR subprocesses force `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, `MKL_NUM_THREADS=4` and `PYTHONUNBUFFERED=1`; training workers set `MUJOCO_EGL_DEVICE_ID` from their local rank. `HOME` supplies standard user-directory defaults.

## examples

Use shared, already-staged data:

```bash
ORCS_DATA_ROOT=/data/orcs .venv/bin/play Orcs-Uolm-AdaptSonic --agent release --viewer viser
```

Play a custom EgoHTR export:

```bash
ORCS_EGOHTR_ROOT=/data/egohtr ORCS_EGOHTR_ROSTER=/data/egohtr/rosters/selection.toml .venv/bin/play Orcs-PerLoco-EgoHtr-AdaptSonic --agent release --viewer viser
```

Reduce setup concurrency:

```bash
LFS_JOBS=1 LFS_GOMAXPROCS=2 bash scripts/setup/sync_data.sh --no-smpl
```

Determinism and solver-warning controls are [CLI/config options](../patches/README.md), not environment variables.
