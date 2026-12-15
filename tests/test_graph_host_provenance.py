"""The swap event's provenance names the program each task id builds: the host resolves the id
through the gym registry, asks the built cfg for its program name and the registry for the module
that owns that name, so every deployable id resolves, an id gym does not know is refused naming it,
and a cfg naming an unregistered program is refused naming both."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from dex_tensors.engine import Program

from dextrah.envs import list_tasks, register_task
from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.envs.graph_host import (
    GraphHost,
    SwapRejected,
    env_cfg_class,
    program_provenance,
    program_task_ids,
)
from dextrah.envs.kuka_allegro.lift.program_env_cfg import (
    DextrahKukaAllegroLiftDistillProgramEnvCfg,
    DextrahKukaAllegroLiftPoseProgramEnvCfg,
    DextrahKukaAllegroLiftProgramEnvCfg,
)
from dextrah.envs.observation_basis import JOINTS
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.program.obs_layout import ObservationRecord, ObsLayout, ObsPart, RoleObs
from dextrah.program.registry import registered_builders
from tests.program.conftest import fake_env_for
from tests.program.newton_capacity import resolve_stated

LIFT_CFGS = {
    "Dextrah-KukaAllegro-Cspace-Lift-Program": DextrahKukaAllegroLiftProgramEnvCfg,
    "Dextrah-KukaAllegro-Pose-Lift-Program": DextrahKukaAllegroLiftPoseProgramEnvCfg,
    "Dextrah-KukaAllegro-Pose-Lift-Distill-Program": DextrahKukaAllegroLiftDistillProgramEnvCfg,
}
LIFT_PROGRAM_IDS = tuple(LIFT_CFGS)


def test_every_program_task_id_resolves_to_a_registered_program_builder():
    for task_id in LIFT_PROGRAM_IDS:
        cfg = env_cfg_class(task_id)()
        info = program_provenance(task_id, cfg)
        assert info["name"] == cfg.PROGRAM, task_id
        assert info["name"] in registered_builders(), task_id
        assert info["module"].startswith("dextrah.tasks."), task_id
        assert info["qualname"], task_id


def test_the_gym_registry_is_the_one_id_to_cfg_path():
    for task_id, cfg_cls in LIFT_CFGS.items():
        assert env_cfg_class(task_id) is cfg_cls


def test_an_id_gym_does_not_know_is_refused_naming_it_and_the_program_ids():
    with pytest.raises(
        SwapRejected, match=r"unknown task id 'Dextrah-KukaAllegro-NoSuchTask'.*program ids: \["
    ):
        env_cfg_class("Dextrah-KukaAllegro-NoSuchTask")


LIFT_PROGRAM_IDS = (
    "Dextrah-KukaAllegro-Cspace-Lift-Program",
    "Dextrah-KukaAllegro-Pose-Lift-Program",
    "Dextrah-KukaAllegro-Pose-Lift-Distill-Program",
)


def test_swap_rejects_invalid_newton_configuration_without_replacing_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task_id = LIFT_PROGRAM_IDS[0]
    host = _swap_host(monkeypatch, task_id, "newton_mjwarp", "newton_renderer")
    old_program = host.env.program
    before = host.env.cfg.to_dict()
    event = host.swap({"builder": task_id, "cfg": {"sim.dt": 0.123}, "env_state": "reset"})
    assert event["status"] == "rejected", event
    assert "sim.dt=0.123 conflicts with the qualified MJWarp cadence" in event["reason"]
    assert host.env.program is old_program
    assert host.env.cfg.to_dict() == before


def test_swap_accepts_per_env_object_spawning_on_newton(monkeypatch: pytest.MonkeyPatch) -> None:
    task_id = LIFT_PROGRAM_IDS[0]
    host = _swap_host(monkeypatch, task_id, "newton_mjwarp", "newton_renderer", per_env=True)
    old_program = host.env.program
    live_physics = host.env.cfg.sim.physics.to_dict()
    assert host.env.cfg.objects.spawn_per_env is True

    event = host.swap(
        {"builder": task_id, "cfg": {"objects.spawn_per_env": True}, "env_state": "reset"}
    )

    assert event["status"] == "ok", event
    assert isinstance(host.env.program, Program)
    assert host.env.program is not old_program
    assert host.current_spec["cfg"]["objects.spawn_per_env"] is True
    host.env.cfg.program_inputs()["obs"].check(host.env.program.observation_refs())
    assert host.env.cfg.sim.physics.to_dict() == live_physics


@pytest.mark.parametrize("physics", ["physx", "newton_mjwarp"])
@pytest.mark.parametrize("per_env", [False, True])
def test_swap_rejects_a_changed_object_spawn_mode(
    monkeypatch: pytest.MonkeyPatch, physics: str, per_env: bool
) -> None:
    task_id = LIFT_PROGRAM_IDS[0]
    host = _swap_host(monkeypatch, task_id, physics, per_env=per_env)
    old_program = host.env.program
    before = host.env.cfg.to_dict()

    event = host.swap(
        {
            "builder": task_id,
            "cfg": {"objects.spawn_per_env": not per_env},
            "env_state": "reset",
        }
    )

    assert event["status"] == "rejected", event
    assert "object spawn mode" in event["reason"]
    assert "live stage" in event["reason"]
    assert host.env.program is old_program
    assert host.env.cfg.to_dict() == before


def test_the_program_ids_are_the_program_tasks():
    """The ids the host accepts are exactly the cfgs that name a program, and every program task
    (a ``ProgramEnvCfg`` registration) names a registered one: the lift programs among them."""
    program_tasks = set()
    for task_id in list_tasks():
        register_task(task_id)
        program_tasks.add(task_id)
    assert set(program_task_ids()) == program_tasks
    assert set(LIFT_PROGRAM_IDS) <= program_tasks
    for task_id in sorted(program_tasks):
        assert (
            program_provenance(task_id, env_cfg_class(task_id)())["name"] in registered_builders()
        )


def test_a_registered_id_whose_cfg_names_no_program_is_refused_not_resolved(monkeypatch):
    import gymnasium as gym

    task_id = LIFT_PROGRAM_IDS[0]
    register_task(task_id)
    monkeypatch.setitem(gym.spec(task_id).kwargs, "env_cfg_entry_point", type("NoProgram", (), {}))
    with pytest.raises(
        SwapRejected,
        match=rf"task id '{task_id}' resolves to NoProgram, which names no program.*program ids: \[",
    ):
        env_cfg_class(task_id)


def test_a_cfg_naming_an_unregistered_program_is_refused_naming_both():
    task_id = LIFT_PROGRAM_IDS[0]
    with pytest.raises(SwapRejected, match=rf"'{task_id}'.*'no_such_program'"):
        program_provenance(task_id, SimpleNamespace(PROGRAM="no_such_program"))


def test_the_host_resolves_swap_builders_through_the_registry_path_alone():
    """GraphHost takes no resolver: a swap's builder id resolves through ``env_cfg_class`` and
    nothing else, so a cfg no gym id names is substituted at that function in a test, not
    through a constructor knob no production caller passes."""
    with pytest.raises(TypeError, match="env_cfg_class"):
        GraphHost(env=SimpleNamespace(), code_checkout_dir=".", env_cfg_class=lambda task_id: None)


def _swap_host(
    monkeypatch: pytest.MonkeyPatch,
    task_id: str,
    physics: str,
    renderer: str = "isaacsim_rtx",
    *,
    per_env: bool | None = None,
) -> GraphHost:
    """Run real cfg/program construction; only the simulator lifecycle is stood in."""
    from dextrah.envs import graph_host
    from dextrah.envs.program_env_cfg import assemble_runtime_cfg, validate_program_cfg

    cfg = resolve_stated(env_cfg_class(task_id)(), physics, renderer)
    if per_env is not None:
        cfg.objects.spawn_per_env = per_env
    validate_program_cfg(cfg)
    assemble_runtime_cfg(cfg)
    env = fake_env_for(cfg)
    env.cfg.action_space = 23
    cfg.build_program(env)  # the boot build records the live task, as DexProgramEnv's does
    env.program = SimpleNamespace(detach=lambda: None, state_dict=lambda: {})
    env.swap_program = lambda program: DexProgramEnv.swap_program(env, program)
    env._configure_observation_cadence = lambda: DexProgramEnv._configure_observation_cadence(env)
    utils = ModuleType("isaaclab.sim.utils")
    utils.stage = SimpleNamespace(get_current_stage=lambda: "live-stage")
    monkeypatch.setitem(sys.modules, "isaaclab.sim.utils", utils)
    omni = ModuleType("omni")
    timeline = ModuleType("omni.timeline")
    timeline.get_timeline_interface = lambda: SimpleNamespace(is_playing=lambda: True)
    omni.timeline = timeline
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.timeline", timeline)
    monkeypatch.setattr(Program, "bind_scene", lambda self: None)
    monkeypatch.setattr(graph_host, "setup_preserving_world", lambda *args, **kwargs: None)
    # The dry cycle is stood in, so is the record it yields: every build records the same one.
    env.observation_contract = stand_in_observation_contract()
    monkeypatch.setattr(
        ProgramEnvCfg,
        "observation_contract",
        lambda self, program, profile: stand_in_observation_contract(),
    )
    return GraphHost(env, initial_spec={"builder": task_id})


def stand_in_observation_contract() -> ObservationRecord:
    """A structural record of one joint-position channel, built as a dry cycle's would be."""
    table = RoleObs(
        policy=ObsLayout("stand_in", (ObsPart("joint_pos_noisy", 23, basis=(JOINTS,)),))
    )
    return table.contract(
        {"policy": {"joint_pos_noisy": torch.zeros(1, 23)}},
        action_dim=23,
        basis={JOINTS: [f"joint_{index}" for index in range(23)]},
    )


@pytest.mark.parametrize(
    ("task_id", "physics", "renderer"),
    [
        (LIFT_PROGRAM_IDS[0], "physx", "isaacsim_rtx"),
        (LIFT_PROGRAM_IDS[0], "newton_mjwarp", "ovrtx"),
        (LIFT_PROGRAM_IDS[0], "newton_mjwarp", "newton_renderer"),
    ],
)
@pytest.mark.parametrize("state", ["carry", "reset"])
def test_swap_builds_a_fresh_registered_cfg_on_the_live_physics(
    monkeypatch: pytest.MonkeyPatch, task_id: str, physics: str, renderer: str, state: str
) -> None:
    host = _swap_host(monkeypatch, task_id, physics, renderer)
    live_physics = host.env.cfg.sim.physics.to_dict()
    event = host.swap({"builder": task_id, "env_state": state})
    assert event["status"] == "ok", event
    assert isinstance(host.env.program, Program)
    host.env.cfg.program_inputs()["obs"].check(host.env.program.observation_refs())
    assert host.env.cfg.sim.physics.to_dict() == live_physics


def test_a_failed_setup_restores_the_outgoing_program(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed incoming setup leaves the outgoing program installed."""
    from dextrah.envs import graph_host

    host = _swap_host(monkeypatch, LIFT_PROGRAM_IDS[0], "physx")
    assert host.swap({"builder": LIFT_PROGRAM_IDS[0], "env_state": "reset"})["status"] == "ok"
    live_program = host.env.program

    def failing_setup(*args, **kwargs):
        raise RuntimeError("setup failed")

    monkeypatch.setattr(graph_host, "setup_preserving_world", failing_setup)
    with pytest.raises(RuntimeError, match="setup failed"):
        host.swap({"builder": LIFT_PROGRAM_IDS[0], "env_state": "reset"})
    assert host.env.program is live_program


@pytest.mark.parametrize(
    "overrides",
    [
        {"sim.physics": "newton_mjwarp"},
        {"sim.physics.bounce_threshold_velocity": 9.0},
        {"renderer_cfg.renderer_type": "ovrtx"},
    ],
)
def test_swap_refuses_live_simulator_changes_without_mutating_it(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, str | float]
) -> None:
    task_id = LIFT_PROGRAM_IDS[0]
    host = _swap_host(monkeypatch, task_id, "physx")
    old_program = host.env.program
    before = host.env.cfg.to_dict()
    event = host.swap({"builder": task_id, "cfg": overrides, "env_state": "reset"})
    assert event["status"] == "rejected"
    assert "live stage" in event["reason"]
    assert host.env.program is old_program
    assert host.env.cfg.to_dict() == before


@pytest.mark.parametrize(
    ("stage", "renderer"),
    [
        ("physx", "isaacsim_rtx"),
        # The live Newton leaf runs the derived graph-safe manager (the Kit-compatible one
        # under ovrtx); the registered preset's leaf names the stock one.
        ("newton_mjwarp", "ovrtx"),
        ("newton_mjwarp", "newton_renderer"),
    ],
)
@pytest.mark.parametrize("physics", ["physx", "newton_mjwarp"])
def test_swap_accepts_an_explicit_physics_leaf_only_when_it_matches_the_stage(
    monkeypatch: pytest.MonkeyPatch, stage: str, renderer: str, physics: str
) -> None:
    task_id = LIFT_PROGRAM_IDS[0]
    host = _swap_host(monkeypatch, task_id, stage, renderer)
    live_physics = host.env.cfg.sim.physics.to_dict()
    selected = resolve_stated(env_cfg_class(task_id)(), physics).sim.physics
    event = host.swap({"builder": task_id, "cfg": {"sim.physics": selected}, "env_state": "reset"})
    assert host.env.cfg.sim.physics.to_dict() == live_physics
    if physics == stage:
        assert event["status"] == "ok", event
    else:
        assert event["status"] == "rejected"
        assert "sim.physics differs from live stage" in event["reason"]
