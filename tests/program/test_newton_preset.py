"""Physics selection preserves the program contract or refuses an unsupported task."""

import re
from types import SimpleNamespace

import pytest
from dex_tensors.engine import Program

from dextrah.compat.isaaclab_cfg import PhysxCfg, resolve_presets
from dextrah.compat.isaaclab_presets import resolve_active_presets
from dextrah.envs.kuka_allegro.lift.program_env_cfg import DextrahKukaAllegroLiftProgramEnvCfg
from dextrah.envs.physics_cfg import DextrahPhysicsCfg
from dextrah.envs.program_env_cfg import program_physics_backend, validate_program_cfg
from dextrah.newton.physics_cfg import DextrahMJWarpCfg
from dextrah.nodes.scene.articulation import (
    ARTICULATION_SIMS,
    ArticulationSim,
    IsaacArticulation,
    NewtonArticulation,
)
from dextrah.nodes.scene.sim_io import resolve_sim_io
from dextrah.physics.backend import PhysicsBackend
from dextrah.robots.base import create_action_layout
from tests.program.conftest import TaskCase, fake_env_for
from tests.program.newton_capacity import resolve_stated

# TacMap tactile tasks: their sensor is PhysX's ray caster, refused at build on Newton by the
# source node each names.
NEWTON_TACTILE_REFUSED = {
    "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program": "SharpaTactileSourceNode",
    "Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program": "ClutterTactileSourceNode",
    "Dextrah-RizonSharpa-TactileFixedCameraClutterLift-Program": "ClutterTactileSourceNode",
}


def _observation_sources(program: Program) -> dict[str, str | tuple[tuple[str, str], ...]]:
    sources = {}
    for role, refs in program.observation_refs().items():
        if isinstance(refs, dict):
            sources[role] = tuple((name, program.graph.ref_key(ref)) for name, ref in refs.items())
        else:
            sources[role] = program.graph.ref_key(refs)
    return sources


def test_newton_preset_preserves_each_task_graph_and_io(task_case: TaskCase) -> None:
    physx_cfg = resolve_presets(task_case.cfg_factory(), selected=("physx",))
    physx_env = fake_env_for(physx_cfg)
    validate_program_cfg(physx_cfg)
    physx_program = physx_cfg.build_program(physx_env)
    task_case.layouts.check(physx_program.observation_refs())
    assert program_physics_backend(physx_cfg) is PhysicsBackend.PHYSX

    newton_cfg = resolve_stated(task_case.cfg_factory(), "newton_mjwarp")
    assert isinstance(newton_cfg.sim.physics, DextrahMJWarpCfg)
    newton_env = fake_env_for(newton_cfg)
    assert newton_env.physics_backend is PhysicsBackend.NEWTON
    validate_program_cfg(newton_cfg)
    if task_case.id in NEWTON_TACTILE_REFUSED:
        source = NEWTON_TACTILE_REFUSED[task_case.id]
        with pytest.raises(ValueError, match=f"{source}: no TactileSim for physics=newton"):
            newton_cfg.build_program(newton_env)
        return

    newton_program = newton_cfg.build_program(newton_env)
    task_case.layouts.check(newton_program.observation_refs())
    assert newton_program.graph.wiring() == physx_program.graph.wiring()
    assert newton_program.entry_names == physx_program.entry_names
    assert _observation_sources(newton_program) == _observation_sources(physx_program)
    assert create_action_layout(newton_env.profile) == create_action_layout(physx_env.profile)
    assert newton_cfg.renderer_cfg.to_dict() == physx_cfg.renderer_cfg.to_dict()
    assert (newton_cfg.sim.dt, newton_cfg.decimation) == (physx_cfg.sim.dt, physx_cfg.decimation)
    assert newton_cfg.scene.replicate_physics is True


def test_a_cfg_declares_the_scene_nodes_its_program_authors_after_cloning(
    task_case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cfg declares exactly the scene nodes its program authors after cloning on Newton
    (the engine's own scene setup splits the built program, with authoring stubbed). No
    registered task authors one, so each validates on Newton. The TacMap tactile tasks
    have no Newton program to split."""
    cfg = resolve_presets(task_case.cfg_factory(), selected=("physx",))
    env = fake_env_for(cfg)
    validate_program_cfg(cfg)
    env.physics_backend = PhysicsBackend.NEWTON
    if task_case.id in NEWTON_TACTILE_REFUSED:
        with pytest.raises(ValueError, match="no TactileSim for physics=newton"):
            cfg.build_program(env)
        return
    program = cfg.build_program(env)
    for node in program.graph.nodes.values():
        if hasattr(node, "setup_scene"):
            monkeypatch.setattr(node, "setup_scene", lambda: None)
    pre_clone: list[object] = []
    scene_nodes = program.setup_scene(None, clone=pre_clone.extend)
    late = {type(node) for node in scene_nodes if not any(node is pre for pre in pre_clone)}
    assert set(cfg.post_clone_scene_nodes()) == late
    validate_program_cfg(resolve_stated(task_case.cfg_factory(), "newton_mjwarp"))


class _PostCloneSceneNode:
    post_clone_setup = True


class _PostCloneLiftCfg(DextrahKukaAllegroLiftProgramEnvCfg):
    """A lift cfg declaring a scene node authored after cloning."""

    def post_clone_scene_nodes(self) -> tuple[type, ...]:
        return (_PostCloneSceneNode,)


def test_newton_refuses_post_clone_scene_nodes_at_validation() -> None:
    """Validation refuses a Newton cfg declaring a scene node authored after cloning,
    before an env, a stage or a clone exists; PhysX accepts it."""
    validate_program_cfg(resolve_presets(_PostCloneLiftCfg(), selected=("physx",)))
    newton_cfg = resolve_stated(_PostCloneLiftCfg(), "newton_mjwarp")
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"physics=newton_mjwarp: the {newton_cfg.PROGRAM!r} program authors "
            "_PostCloneSceneNode after cloning"
        ),
    ):
        validate_program_cfg(newton_cfg)


@pytest.mark.parametrize("selected", [(), ("physx",)], ids=["default", "explicit"])
def test_newton_preset_physx_leaf_is_unchanged(
    task_case: TaskCase, selected: tuple[str, ...]
) -> None:
    cfg = task_case.cfg_factory()
    expected_values = DextrahPhysicsCfg().physx.to_dict()
    resolve_presets(cfg, selected=selected)
    assert isinstance(cfg.sim.physics, PhysxCfg)
    assert cfg.sim.physics.to_dict() == expected_values
    env = fake_env_for(cfg)
    validate_program_cfg(cfg)
    cfg.build_program(env)
    assert cfg.sim.physics.to_dict() == expected_values


def test_newton_preset_unresolved_holder_is_refused() -> None:
    cfg = DextrahKukaAllegroLiftProgramEnvCfg()
    cfg.renderer_cfg = cfg.renderer_cfg.default
    message = re.escape(
        "sim.physics is the unresolved DextrahPhysicsCfg preset: select "
        "physics=physx or physics=newton_mjwarp (a direct caller runs resolve_presets)"
    )
    with pytest.raises(ValueError, match=message):
        validate_program_cfg(cfg)
    with pytest.raises(ValueError, match=message):
        program_physics_backend(cfg)


def test_newton_preset_unknown_leaf_is_refused() -> None:
    cfg = resolve_presets(DextrahKukaAllegroLiftProgramEnvCfg())
    cfg.sim.physics = SimpleNamespace()
    with pytest.raises(ValueError, match="the program runs PhysX or Newton MJWarp"):
        validate_program_cfg(cfg)


@pytest.mark.parametrize("field", ["physics_backend", "newton_profile"])
def test_newton_preset_retired_fields_name_the_replacement(field: str) -> None:
    cfg = DextrahKukaAllegroLiftProgramEnvCfg()
    with pytest.raises(
        ValueError,
        match=re.escape(f"env.{field} was removed; select physics=newton_mjwarp or physics=physx"),
    ):
        setattr(cfg, field, "newton")


@pytest.mark.parametrize("field,value", [("num_substeps", 1), ("use_cuda_graph", False)])
def test_newton_preset_unqualified_settings_are_refused(field: str, value: int | bool) -> None:
    cfg = resolve_stated(DextrahKukaAllegroLiftProgramEnvCfg(), "newton_mjwarp")
    setattr(cfg.sim.physics, field, value)
    with pytest.raises(
        ValueError, match=rf"sim.physics.{field} conflicts with the qualified MJWarp settings"
    ):
        validate_program_cfg(cfg)


def test_newton_preset_none_is_the_explicit_isaaclab_physx_default() -> None:
    cfg = resolve_presets(DextrahKukaAllegroLiftProgramEnvCfg())
    cfg.sim.physics = None
    validate_program_cfg(cfg)
    assert program_physics_backend(cfg) is PhysicsBackend.PHYSX


def test_newton_preset_unknown_selection_is_refused() -> None:
    with pytest.raises(ValueError, match="unsupported_backend"):
        resolve_active_presets(
            DextrahKukaAllegroLiftProgramEnvCfg(),
            explicit={"sim.physics": "unsupported_backend"},
        )


@pytest.mark.parametrize("preset", ["physx", "newton_mjwarp"])
@pytest.mark.parametrize("renderer", ["isaacsim_rtx", "newton_renderer", "ovrtx"])
def test_newton_preset_renderer_does_not_select_the_physics(preset: str, renderer: str) -> None:
    cfg = resolve_stated(DextrahKukaAllegroLiftProgramEnvCfg(), preset, renderer)
    env = fake_env_for(cfg)
    validate_program_cfg(cfg)
    cfg.build_program(env)
    selected = resolve_sim_io("articulation", None, ArticulationSim, ARTICULATION_SIMS, env)
    expected = IsaacArticulation if preset == "physx" else NewtonArticulation
    assert type(selected) is expected


def test_newton_preset_injected_sim_does_not_require_an_env_backend() -> None:
    injected = IsaacArticulation()
    selected = resolve_sim_io(
        "articulation", injected, ArticulationSim, ARTICULATION_SIMS, SimpleNamespace()
    )
    assert selected is injected
