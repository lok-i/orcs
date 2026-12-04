# Simulator compatibility

`mjlab_core.patch` applies to the mjlab revision in `deps.lock`. It preserves
world-frame velocity rewards and their saved-config imports, adapts pose access
to MuJoCo Warp's quaternion API, warms sensor resources before CUDA capture,
and retains the consumer's rsl_rl fork. Host viewers translate absent variant
mesh slots to transparent empty geometry without changing the GPU model. The local
version suffix identifies this patched source; it is not a published mjlab release.
Task discovery checks required APIs and reports setup instructions if they are
missing. Standalone setup supplies this patch; consumers supply compatible APIs
through their own dependency setup. Bare `import orcs` remains lightweight.

Deterministic physics is opt-in: `--env.sim.deterministic True` in train, play
and tracking evaluation. It enables contact/constraint sorting and deterministic
atomics before capture, keeps overflow warnings, and forwards determinism to
sensor contexts. It does not guarantee deterministic learning or cross-GPU parity.
The G1 model contract is documented [separately](../docs/g1_compatibility.md).

Solver/line-search iteration-limit prints are off by default. Enable them with
`--env.sim.warn-solver-iterations True` in train, play or evaluation. This changes
only printing: limits, convergence checks and recorded overflow flags are unchanged;
contact, constraint and sensor-capacity warnings remain enabled.
ORCS factories explicitly set both flags to false. Play/evaluation preserve
factory values unless a CLI override is supplied.

The native viewer owns and joins its render thread before GLFW shutdown,
working around [MuJoCo #3923](https://github.com/google-deepmind/mujoco/issues/3923).
This uses MuJoCo 4.x's internal launcher (4.0.1-4.1.0); remove it when public handles wait
for render cleanup. macOS retains its upstream UI-thread launcher.

Setup applies patches in lock order and records the resulting diff in Git
metadata. Repeated setup verifies that diff and refuses unrelated edits.
Consumers may append their own patches in their lock. Review against the pinned
upstream commit; never edit a materialized dependency to bypass verification.

Modified mjlab excerpts: Copyright 2025 The mjlab Developers, Apache-2.0.
The [upstream license](../LICENSES/mjlab-Apache-2.0.txt) is retained.
