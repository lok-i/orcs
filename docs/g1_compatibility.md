# G1 compatibility

Simulator upgrades preserve the robot used by the frozen SONIC controllers.
`orcs.assets.g1.flat_hand_spec()` excludes eight coupled ankle-stop tendons added
between mjlab `11ffee9816e1d0644e538854bfb8dd8acb82ebba` and the pinned
`a982b2105607524dd5f3567e12ae6cbc325113de`.

The factory validates joint names, coefficients, ranges and limit activation
before deletion. Unknown or incomplete sets require review. Other tendons,
individual ankle limits and the existing flat-hand collision changes survive.
Consumers composing this factory inherit the same mechanics; upstream mjlab's
robot factory is unchanged.

`tests/test_g1_compatibility.py` checks joint/actuator order, limits, gains,
armature, damping, friction, mass/inertia and collision arrays against
`tests/fixtures/g1_contract.json`. The fixture came from ORCS `a0efd45`, mjlab
`11ffee9816e1d0644e538854bfb8dd8acb82ebba` and MuJoCo Core 4.0.1, before the
ankle-stop migration. It contains no policy or task data. Tests also verify that
unrelated tendons survive and unfamiliar stops fail before mutation.

Do not regenerate the fixture to make an upgrade pass. Explain each mismatch.
Matching mechanical arrays does not establish trajectory or policy parity:
solver/contact changes require released-policy rollouts and training checks.
Adopting coupled ankle stops would be a separate robot-model change.
