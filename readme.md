# <img src="docs/media/logo.png" alt="" height="20"> orcs

*Optimize, Retarget, Control Suite*

training and retargeting tools for privileged humanoid control:

- LoRA adaptation of frozen [SONIC](https://nvlabs.github.io/GEAR-SONIC/) and [SuperMimic](https://supermimic.github.io) trackers
- kinodynamic retargeting of SMPL motions

## tasks

<table>
  <tr>
    <td align="center">
      <a href="src/orcs/tasks/perloco"><img width="360" src="docs/media/perloco_omre.gif" alt="Orcs-PerLoco-OmRe-AdaptSonic"></a><br>
      <code>Orcs-PerLoco-OmRe-AdaptSonic</code>
    </td>
    <td align="center">
      <a href="src/orcs/tasks/uolm"><img width="360" src="docs/media/uolm.gif" alt="Orcs-Uolm-AdaptSonic"></a><br>
      <code>Orcs-Uolm-AdaptSonic</code>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="src/orcs/tasks/perloco"><img width="360" src="docs/media/perloco_grail.gif" alt="Orcs-PerLoco-Grail-AdaptSonic"></a><br>
      <code>Orcs-PerLoco-Grail-AdaptSonic</code>
    </td>
    <td align="center">
      <a href="src/orcs/tasks/dodge"><img width="360" src="docs/media/dodge.gif" alt="Orcs-Dodge-AdaptSonic"></a><br>
      <code>Orcs-Dodge-AdaptSonic</code>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="src/orcs/tasks/perloco"><img width="360" src="docs/media/perloco_grail_smpl.gif" alt="Orcs-PerLoco-Grail-AdaptSonic-Smpl"></a><br>
      <code>Orcs-PerLoco-Grail-AdaptSonic-Smpl</code>
    </td>
    <td align="center">
      <a href="src/orcs/tasks/uolm"><img width="360" src="docs/media/smallbox_table_smpl.gif" alt="Orcs-Uolm-SmallCubeTable-AdaptSonic-Smpl"></a><br>
      <code>Orcs-Uolm-SmallCubeTable-AdaptSonic-Smpl</code>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="docs/ego_htr.md"><img width="360" src="docs/media/egohtr.gif" alt="Orcs-PerLoco-EgoHtr-AdaptSonic: 05 window crossing"></a><br>
      <code>Orcs-PerLoco-EgoHtr-AdaptSonic</code>
    </td>
    <td align="center">
      <a href="docs/tasks/bicycle_kick.md"><img width="360" src="docs/media/bicycle_kick.gif" alt="Orcs-BicycleKick-AdaptSuperMimic"></a><br>
      <code>Orcs-BicycleKick-AdaptSuperMimic</code>
    </td>
  </tr>
</table>

## install

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/), Git LFS,
and GitHub SSH access.

```bash
git clone https://github.com/lok-i/orcs && cd orcs
uv venv --prompt orcs
source .venv/bin/activate
```

full:

```bash
bash scripts/setup/sync_deps.sh
bash scripts/setup/sync_data.sh
```

lean:

```bash
bash scripts/setup/sync_deps.sh --no-smpl
bash scripts/setup/sync_data.sh --no-smpl
```

`--no-smpl` skips SMPL support as full setup prompts for three licensed SMPL-X model files (details: [PerLoco](docs/tasks/perloco.md) · [SMPL retargeting](docs/smpl_retargeting.md)).

BicycleKick needs your own BONES-SEED clip: place `flip_360_001__A304.csv` in `data/boneseed/` before `sync_data.sh`, or run `orcs-make-bicycle-kick` after ([setup](docs/tasks/bicycle_kick.md#setup)).

## play

```bash
# release
play Orcs-PerLoco-EgoHtr-AdaptSonic --agent release --num-envs 2 --viewer viser # one policy: rocky ascent + window crossing
play Orcs-BicycleKick-AdaptSuperMimic --agent release --viewer native # needs your BicycleKick reference (install)

# initial
play Orcs-Uolm-AdaptSonic --agent initial --viewer native
play Orcs-Uolm-AdaptSuperMimic --agent initial --viewer native # any robot-space -AdaptSonic task has a SuperMimic twin
play Orcs-BicycleKick-AdaptSuperMimic --agent initial --viewer native # standing start, ball served onto the flip

# trained
play Orcs-PerLoco-OmRe-AdaptSonic --agent trained \
  --checkpoint-file /path/to/checkpoint.pt --viewer native # from local checkpoint

play Orcs-PerLoco-OmRe-AdaptSonic --agent trained \
  --wandb-run-path entity/project/run-id --viewer native # from wandb

# zero
play Orcs-PerLoco-Grail-AdaptSonic-Smpl --agent zero --viewer native

# random
play Orcs-Uolm-SmallCubeTable-AdaptSonic-Smpl --agent random --viewer native
```

released checkpoints from [`lkrajan/orcs`](https://huggingface.co/lkrajan/orcs) are auto-downloaded on demand.

## train

```bash
train Orcs-Uolm-AdaptSonic --env.scene.num-envs 4096
train Orcs-PerLoco-Grail-AdaptSonic --env.scene.num-envs 4096
train Orcs-Uolm-AdaptSuperMimic --env.scene.num-envs 4096
train Orcs-BicycleKick-AdaptSuperMimic --env.scene.num-envs 4096 # docs/tasks/bicycle_kick.md
```

## retarget

**scripted**

```bash
orcs-pseudo-retarget --scene perloco-grail --all
orcs-pseudo-retarget --scene uolm --all
```

`--all`: every sample in the scene's default motion sets.
[options and setup](docs/smpl_retargeting.md).

**agentic**

launch the review viewer:

```bash
.venv/bin/python -m orcs.cli.ego_htr view --port 8085
```

then ask your coding agent:

```text
read src/orcs/ego_htr/SKILL.md. help me prepare and retarget
an EgoHTR clip, then revise it from my frame comments in the viewer.
```

> **note:** currently supports EgoHTR → G1 through UMR.
> [setup and workflow](docs/ego_htr.md#use).

## paths

| variable | default |
|---|---|
| `ORCS_DATA_ROOT` | `<repo>/data` |
| `ORCS_DEPS_ROOT` | `<repo>/dependencies` |
| `ORCS_ASSETS_SOURCE` | host assets checkout, then installed `assets` package |
| `ORCS_SMPLX_DIR` | `<deps>/body_models` |
| `ORCS_RELEASE_ROOT` | `~/.cache/orcs/releases` or `$XDG_CACHE_HOME/orcs/releases` |

## contributing

[Contribution guide](CONTRIBUTING.md): PR format, dependency changes and validation.

## license and credits

ORCS code and documentation are [BSD-3-Clause](LICENSE). Third-party code,
models, datasets, and body-model files retain their upstream terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

ORCS builds on [SONIC](https://nvlabs.github.io/GEAR-SONIC/),
[SuperMimic](https://supermimic.github.io),
[GRAIL](https://github.com/NVlabs/GRAIL),
[OmniRetarget](https://omniretarget.github.io/),
[DexMachina](https://github.com/MandiZhao/dexmachina),
[ResMimic](https://resmimic.github.io/),
[MimicKit](https://github.com/xbpeng/MimicKit),
[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed),
[mjlab](https://github.com/mujocolab/mjlab),
[RSL-RL](https://github.com/leggedrobotics/rsl_rl),
[EgoHTR](https://huggingface.co/datasets/leggedrobotics/egohtr), and
[UMR](https://hanyang9.github.io/UMR/).
Thank you to their authors and contributors. Please cite the projects and datasets
you use.

## citation

`orcs` was developed as part of [ViBe](https://arxiv.org/abs/2609.09918). If you
use this repository in your research, please consider citing:

```bibtex
@misc{krishna2026vibe,
  title={ViBe: Visual Behavior Adaptation for Perceptive Humanoid Whole-Body Control},
  author={Lokesh Krishna and Sarvesh Venkatesan and An Zhang and Quan Nguyen},
  year={2026},
  eprint={2609.09918},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2609.09918},
}
```
