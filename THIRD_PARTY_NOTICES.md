# Third-party notices

The BSD-3-Clause license at the repository root applies only to original ORCS
material. Third-party material retains its upstream terms.

## Adapted code

`src/orcs/tasks/dodge/mdp/rewards.py::ball_clearance` adapts MimicKit's
`compute_dodge_reward` from its SMP dodgeball environment.

- Source: [xbpeng/MimicKit](https://github.com/xbpeng/MimicKit)
- License: Apache-2.0; see `LICENSES/Apache-2.0.txt`
- Citation: Xue Bin Peng, *MimicKit: A Reinforcement Learning Framework for
  Motion Imitation and Control*, arXiv:2510.13794, 2025.

## Third-party assets

`src/orcs/assets/textures/soccer_ball/*.png` (the soccer ball's cube texture) are
copied unmodified from DeepMind's [dm_control](https://github.com/google-deepmind/dm_control),
`dm_control/locomotion/soccer/assets/soccer_ball/` at commit
`03bebdf9eea0cbab480aa4882adbc4184b850835`.

- License: Apache-2.0; see `LICENSES/Apache-2.0.txt`
- Citation: Yuval Tassa et al., *dm_control: Software and Tasks for Continuous
  Control*, Software Impacts 6, 2020.

## Datasets consumed at build time

`orcs-make-bicycle-kick` (`src/orcs/cli/make_bicycle_kick_reference.py`) builds the BicycleKick task's
reference from a user-supplied [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed)
clip, which it stages under `data/boneseed/`. The staged clip and the resulting
reference are BONES-SEED-derived material under BONES-SEED's terms. ORCS ships
only the builder and never ships, uploads, or logs either; each user regenerates
them from their own licensed copy. The
SuperMimic checkpoint the task adapts (shipped by `mocke`) was trained on
BONES-SEED; see `mocke`'s notices.

## Research provenance

The EgoHTR integration patch in `src/orcs/ego_htr/patches/umr_egohtr.patch`
modifies [UMR](https://github.com/hanyang9/UMR) at commit
`d1cdaedaf67a827198da71c5fa831f48b2e51f91`. UMR's MIT notice is preserved in
[`LICENSES/UMR-MIT.txt`](LICENSES/UMR-MIT.txt). The UMR checkout, robot assets and
learned correspondence weights remain external to the Python package.

ORCS's virtual-assistance implementation and SMPL seed-state pipeline were
written for this repository. They build on ideas described by the following
works; no source code from them is bundled here:

- Mandi Zhao, Yifan Hou, Dieter Fox, Yashraj Narang, Ajay Mandlekar, and
  Shuran Song, *DexMachina: Functional Retargeting for Bimanual Dexterous
  Manipulation*, arXiv:2505.24853, 2025.
- Siheng Zhao, Yanjie Ze, Yue Wang, C. Karen Liu, Pieter Abbeel, Guanya Shi,
  and Rocky Duan, *ResMimic: From General Motion Tracking to Humanoid
  Whole-body Loco-Manipulation via Residual Learning*, arXiv:2510.05070, 2025.

## External dependencies and data

The following projects are resolved separately and are not relicensed or
bundled in the ORCS Python distribution:

| Dependency or data | Use | Upstream terms |
|---|---|---|
| [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) via Mocke | Frozen motion prior and compatible contracts | Apache-2.0 code; NVIDIA Open Model License weights |
| [GRAIL](https://github.com/NVlabs/GRAIL) | Terrain-motion source dataset | NVIDIA's upstream repository and data terms |
| [OmniRetarget Dataset](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset) | Retargeted terrain and object motions | MIT as declared by its dataset card |
| [SMPL-X](https://smpl-x.is.tue.mpg.de/) | Manually supplied body-model files | SMPL-X model license |
| [EgoHTR](https://huggingface.co/datasets/leggedrobotics/egohtr) | Selected human motions, terrain scans and processed 03/05 pairs | CC-BY-4.0; original dataset access conditions also apply to its downloaders. Attribution, modifications and a conditions summary travel in processed sample metadata and terrain provenance. |
| [UMR](https://github.com/hanyang9/UMR) | Optional scene-aware G1 retargeting | MIT; integration patch notice above |
| [CoACD](https://github.com/SarahWeiii/CoACD) | Optional terrain collision decomposition | Its upstream distribution and license |
| [mjlab](https://github.com/mujocolab/mjlab), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), and the installed assets package | Simulation, learning, and model assets | Their respective distributions and licenses |

Users are responsible for obtaining restricted datasets and body models and
for complying with their terms. A citation or acknowledgement does not replace
a license.
