"""Shared simulator contracts needed by released ORCS policies."""

from dataclasses import asdict
from importlib import import_module
from threading import Event, Thread
from types import SimpleNamespace

import mjlab
import mujoco
import mujoco_warp as mjwarp
import numpy as np
import pytest
import torch
import tyro
from mjlab.entity.data import EntityData
from mjlab.scripts.play import PlayConfig
from mjlab.sim import SimulationCfg


@pytest.mark.parametrize("kind", ["geom", "site"])
def test_pose_api_reads_scalar_first_quaternions(kind):
    half = 2.0 ** -0.5
    positions = torch.tensor([[[1.0, 2.0, 3.0]]])
    # 90 degrees about Z, in MuJoCo's wxyz convention; no matrix field exists.
    rotations = torch.tensor([[[half, 0.0, 0.0, half]]])
    entity = SimpleNamespace(
        indexing=SimpleNamespace(**{f"{kind}_ids": torch.tensor([0])}),
        data=SimpleNamespace(**{f"{kind}_xpos": positions, f"{kind}_xquat": rotations}),
    )
    pose = getattr(EntityData, f"{kind}_pose_w").fget(entity)
    torch.testing.assert_close(pose, torch.tensor([[[1.0, 2.0, 3.0, half, 0.0, 0.0, half]]]))



def test_determinism_cli_and_serialized_config():
    cfg = tyro.cli(PlayConfig, args=["--env.sim.deterministic", "True", "--env.seed", "42"],
                   config=mjlab.TYRO_FLAGS)
    assert cfg.env.sim.deterministic is True
    assert cfg.env.seed == 42
    assert SimulationCfg().deterministic is False
    sim = SimulationCfg(deterministic=True)
    assert asdict(sim)["deterministic"] is True
    opt = object.__new__(mjwarp.Option)
    sim.apply_wp_opt(opt)
    assert opt.deterministic == mjwarp.DeterminismType.ALL
    solver_warnings = mjwarp.OverflowType.ITERATIONS | mjwarp.OverflowType.LS_ITERATIONS
    assert opt.warn_overflow == mjwarp.OverflowType.ALL & ~solver_warnings
    SimulationCfg().apply_wp_opt(opt)
    assert opt.deterministic == mjwarp.DeterminismType.NONE


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("warn", [False, True])
def test_solver_warning_control_preserves_capacity_warnings(deterministic, warn):
    opt = object.__new__(mjwarp.Option)
    opt.warn_overflow = True
    sim = SimulationCfg(deterministic=deterministic, warn_solver_iterations=warn)
    sim.apply_wp_opt(opt)
    limits = mjwarp.OverflowType.ITERATIONS | mjwarp.OverflowType.LS_ITERATIONS
    assert opt.warn_overflow & limits == (limits if warn else 0)
    assert opt.warn_overflow & ~limits == mjwarp.OverflowType.ALL & ~limits
    parsed = tyro.cli(PlayConfig, args=["--env.sim.warn-solver-iterations", str(warn)],
                      config=mjlab.TYRO_FLAGS)
    assert parsed.env.sim.warn_solver_iterations is warn
    assert asdict(sim)["warn_solver_iterations"] is warn


@pytest.mark.parametrize("factory", [False, True])
@pytest.mark.parametrize("override", [None, False, True])
@pytest.mark.parametrize("entry", ["play", "initial", "evaluate"])
def test_cli_preserves_factory_values_unless_overridden(monkeypatch, factory, override, entry):
    module = import_module("mjlab.tasks.tracking.scripts.evaluate" if entry == "evaluate"
                           else "mjlab.scripts.play")
    env = SimpleNamespace(sim=SimulationCfg(deterministic=factory,
                                          warn_solver_iterations=factory), seed=17)
    args = ["--device", "cpu"]
    if entry == "evaluate":
        args += ["--wandb-run-path", "unused"]
    else:
        args += ["--agent", "initial" if entry == "initial" else "zero"]
    if override is not None:
        args += ["--env.sim.deterministic", str(override),
                 "--env.sim.warn-solver-iterations", str(override), "--env.seed", "0"]
    cfg = tyro.cli(module.EvaluateConfig if entry == "evaluate" else module.PlayConfig,
                   args=args, config=mjlab.TYRO_FLAGS)

    class BeforeEnvironment(Exception):
        pass

    def stop(_):
        raise BeforeEnvironment

    monkeypatch.setattr(module, "configure_torch_backends", lambda: None)
    monkeypatch.setattr(module, "load_env_cfg", lambda *a, **k: env)
    monkeypatch.setattr(module, "load_rl_cfg", stop)
    with pytest.raises(BeforeEnvironment):
        (module.run_evaluate if entry == "evaluate" else module.run_play)("unused", cfg)
    expected = factory if override is None else override
    assert env.sim.deterministic is expected
    assert env.sim.warn_solver_iterations is expected
    assert env.seed == (17 if override is None else 0)


@pytest.mark.parametrize("play", [False, True])
def test_orcs_factories_pin_defaults_even_if_backend_defaults_change(monkeypatch, play):
    from orcs.tasks import dodge, perloco, uolm

    # Dataclass defaults are arguments to its generated __init__.
    monkeypatch.setitem(SimulationCfg.__init__.__kwdefaults__, "deterministic", True)
    monkeypatch.setitem(SimulationCfg.__init__.__kwdefaults__, "warn_solver_iterations", True)
    assert SimulationCfg().deterministic is True
    for package in (dodge, perloco, uolm):
        for task, factory, _ in package._TASKS:
            if task in package.SKIP_REASON:
                continue
            cfg = factory(play=play)
            assert cfg.sim.deterministic is False, task
            assert cfg.sim.warn_solver_iterations is False, task


def test_missing_backend_api_has_actionable_setup_error(monkeypatch):
    from mjlab.tasks.tracking.mdp import rewards

    from orcs.core._mjlab_compat import check_backend

    check_backend()
    monkeypatch.delattr(rewards, "motion_global_body_linear_velocity_error_exp")
    with pytest.raises(RuntimeError, match="motion_global_body_linear_velocity_error_exp") as exc:
        check_backend()
    assert "bash scripts/setup/sync_deps.sh" in str(exc.value)
    assert "Consumer:" in str(exc.value)


def test_native_close_waits_for_render_cleanup_and_is_repeatable():
    from mjlab.viewer.native.viewer import NativeMujocoViewer

    requested, destroyed = Event(), Event()

    def render():
        requested.wait()
        destroyed.set()

    viewer = object.__new__(NativeMujocoViewer)
    viewer.viewer = SimpleNamespace(close=requested.set)
    viewer.log = lambda *args: None
    thread = viewer._viewer_thread = Thread(target=render)
    thread.start()
    try:
        viewer.close()
        assert destroyed.is_set() and not thread.is_alive()
        viewer.close()
    finally:
        requested.set()
        thread.join()



@pytest.mark.parametrize("error", [0.0, 2.0])
def test_preserved_velocity_rewards_use_world_frame(error):
    from mjlab.tasks.tracking.mdp import rewards

    command = SimpleNamespace(
        cfg=SimpleNamespace(body_names=("pelvis",)),
        body_lin_vel_w=torch.tensor([[[1.0, 0.0, 0.0]]]),
        robot_body_lin_vel_w=torch.tensor([[[1.0 + error, 0.0, 0.0]]]),
        body_ang_vel_w=torch.tensor([[[0.0, 1.0, 0.0]]]),
        robot_body_ang_vel_w=torch.tensor([[[0.0, 1.0 + error, 0.0]]]),
        # No anchor-yaw/relative-velocity attributes: the old contract never reads them.
    )
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: command))
    for fn in (rewards.motion_global_body_linear_velocity_error_exp,
               rewards.motion_global_body_angular_velocity_error_exp):
        torch.testing.assert_close(fn(env, "motion", 1.0), torch.exp(torch.tensor([-error**2])))


@pytest.mark.parametrize("rgba_worlds", [1, 2])
def test_host_viewer_masks_absent_meshes_and_restores_them_on_world_switch(rgba_worlds):
    from mjlab.viewer.model_sync import sync_model_fields
    from mjlab.viewer.viser.scene import MjlabViserScene
    from mjviser.conversions import merge_geoms

    model = mujoco.MjModel.from_xml_string("""<mujoco>
      <asset><mesh name="tetra" vertex="0 0 0  .1 0 0  0 .1 0  0 0 .1"/></asset>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body><freejoint/><geom type="box" size=".05 .05 .05"/>
          <geom name="slot" type="mesh" mesh="tetra"/></body>
      </worldbody>
    </mujoco>""")
    gid = model.geom("slot").id
    shared = {name: torch.from_numpy(getattr(model, name).copy())
              for name in ("geom_type", "geom_contype", "geom_conaffinity")}
    shared["geom_rgba"] = torch.from_numpy(model.geom_rgba.copy()).repeat(rgba_worlds, 1, 1)
    if rgba_worlds == 2:
        shared["geom_rgba"][1, gid] = torch.tensor([.2, .4, .6, .8])
    per_world = {name: torch.from_numpy(getattr(model, name).copy()).repeat(2, *(
        1 for _ in getattr(model, name).shape)) for name in ("geom_dataid", "geom_size")}
    per_world["geom_dataid"][0, gid] = -1
    per_world["geom_size"][0, gid] = 0
    simulation = SimpleNamespace(**shared, **per_world)
    before = {name: value.clone() for name, value in vars(simulation).items()}
    fields = set(per_world) | ({"geom_rgba"} if rgba_worlds == 2 else set())
    scene = object.__new__(MjlabViserScene)
    scene.mj_model = model
    scene._sim_model = simulation
    scene._expanded_fields = fields
    data = mujoco.MjData(model)
    for world in (0, 1, 0, 1):
        sync_model_fields(model, simulation, fields, world)
        if world == 0:
            assert model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_SPHERE
            assert not model.geom_size[gid].any()
            assert model.geom_contype[gid] == model.geom_conaffinity[gid] == 0
            assert model.geom_rgba[gid, 3] == 0
        else:
            assert model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
            assert model.geom_contype[gid] == model.geom_conaffinity[gid] == 1
            np.testing.assert_array_equal(model.geom_size, per_world["geom_size"][world])
            np.testing.assert_array_equal(model.geom_rgba, shared["geom_rgba"][world % rgba_worlds])
        # Exercise Viser's actual selection and mesh conversion. Empty slots
        # must never reach trimesh's sphere builder, which emits NaN vertices.
        variants = scene._body_variants(world)
        visible_geoms = [g for _, _, ids in variants for g in ids]
        assert (gid in visible_geoms) == (world == 1)
        for _, _, ids in variants:
            assert np.isfinite(merge_geoms(model, ids).vertices).all()
        # This host call crashed when a missing Warp mesh was passed through.
        mujoco.mj_forward(model, data)
        assert np.isfinite(data.qacc).all()
    for name, expected in before.items():
        torch.testing.assert_close(getattr(simulation, name), expected)


def test_uolm_ghosts_keep_each_worlds_geometry_and_model_identity():
    from orcs.tasks.uolm.mdp.commands import ObjectMotionCommand

    model = mujoco.MjModel.from_xml_string("""<mujoco>
      <asset><mesh name="tetra" vertex="0 0 0  .1 0 0  0 .1 0  0 0 .1"/></asset>
      <worldbody>
        <body><freejoint/><geom type="sphere" size=".1" contype="0" conaffinity="0"/></body>
        <body><freejoint/><geom name="object" type="mesh" mesh="tetra"
          contype="0" conaffinity="0"/></body>
      </worldbody>
    </mujoco>""")
    gid = model.geom("object").id
    fields = {name: torch.from_numpy(getattr(model, name).copy()).repeat(
        (2,) + (1,) * getattr(model, name).ndim)
        for name in ("geom_dataid", "geom_matid", "geom_pos", "geom_quat", "geom_size")}
    fields["geom_pos"][1, gid] = torch.tensor([.2, .3, .4])
    fields["geom_quat"][1, gid] = torch.tensor([2 ** -.5, 0, 0, 2 ** -.5])
    shared = {name: torch.from_numpy(getattr(model, name).copy())
              for name in ("geom_type", "geom_contype", "geom_conaffinity")}
    shared["geom_rgba"] = torch.from_numpy(model.geom_rgba.copy()).unsqueeze(0)
    sim_model = SimpleNamespace(**shared, **fields)
    before = {name: value.clone() for name, value in vars(sim_model).items()}
    robot = SimpleNamespace(indexing=SimpleNamespace(
        free_joint_q_adr=torch.arange(7), joint_q_adr=torch.empty(0, dtype=torch.long)))
    command = SimpleNamespace(
        cfg=SimpleNamespace(command_space="robot", entity_name="robot"), num_envs=2,
        _env=SimpleNamespace(scene={"robot": robot}, sim=SimpleNamespace(
            mj_model=model, model=sim_model, expanded_fields=set(fields))),
        object=SimpleNamespace(indexing=SimpleNamespace(free_joint_q_adr=torch.arange(7, 14))),
        _ghost_models={}, _ghost_color=np.array([.2, .8, .2, .4]),
        body_pos_w=torch.zeros(2, 1, 3), body_quat_w=torch.tensor([[[1., 0, 0, 0]]] * 2),
        joint_pos=torch.empty(2, 0), object_pos_w=torch.zeros(2, 3),
        object_quat_w=torch.tensor([[1., 0, 0, 0]] * 2),
        _debug_vis_goal=lambda *args: None,
    )
    queued = []
    visualizer = SimpleNamespace(
        get_env_indices=lambda _: [0, 1], add_frame=lambda **kwargs: None,
        add_ghost_mesh=lambda qpos, model, label: queued.append((qpos, model, label)),
    )
    for _ in range(2):
        queued.clear()
        ObjectMotionCommand._debug_vis_impl(command, visualizer)
        assert queued[0][1] is not queued[1][1]
        for world, (qpos, ghost, _) in enumerate(queued):
            assert ghost is command._ghost_models[world] and ghost is not model
            for name, expected in fields.items():
                np.testing.assert_array_equal(getattr(ghost, name), expected[world])
            data = mujoco.MjData(ghost)
            data.qpos[:] = qpos
            mujoco.mj_forward(ghost, data)
            np.testing.assert_allclose(data.geom_xpos[gid], fields["geom_pos"][world, gid])
            assert np.isfinite(data.geom_xmat).all()
    for name, expected in before.items():
        torch.testing.assert_close(getattr(sim_model, name), expected)
