"""Resolve real external-task presets before choosing the simulation runtime."""

import argparse
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import gymnasium as gym
import isaaclab.app
import isaaclab_isaacsim.app
import pytest
import torch
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.launch import add_camera_arg, build_train_parser, validate_train_args
from dex_rl.utils.recovery import OwnRunRecovery
from isaaclab.app import launch_simulation as launch_public_simulation
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
from isaaclab_newton.physics import KaminoPADMMSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_tasks.utils import PresetCfg
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from dextrah.training.asset_pins import RunAssets
from dextrah.training.dex_rl_simulation import prepare_training_environment
from dextrah.training.simulation_runtime import SimulationRuntime

Task = tuple[argparse.Namespace, Path, list[str]]


@configclass
class PhysicsPresets(PresetCfg):
    isaacsim_physx = PhysxCfg()
    ovphysx = OvPhysxCfg()
    physx = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp = NewtonCfg()
    newton_kamino = NewtonCfg(solver_cfg=KaminoPADMMSolverCfg())
    default = isaacsim_physx


@configclass
class KitRendererPresets(MultiBackendRendererCfg):
    """Tasks may assign different meanings to the same preset name."""

    rtx = IsaacRtxRendererCfg()
    default = IsaacRtxRendererCfg()


class KitRestart(Exception):
    def __init__(self, environment: dict[str, str]) -> None:
        self.environment = environment


@pytest.fixture
def task(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Task]:
    events = []
    config_path = tmp_path / "agent.yaml"
    config_path.write_text(
        "algorithm: ppo\nalgo_cfg: {gamma: 0.99}\npolicy: {}\n"
        "obs_groups: {obs: [proprio]}\nrollout_horizon: 16\n"
    )

    @configclass
    class EnvCfg(DirectRLEnvCfg):
        sim = SimulationCfg(physics=PhysicsPresets(), visualizer_cfgs=[])
        scene = InteractiveSceneCfg(num_envs=2, env_spacing=1.0)
        renderer_cfg = MultiBackendRendererCfg()
        requires_kit: bool = False
        finalized: bool = False
        renderer_at_finalize: str = ""

        def finalize(self, groups: dict[str, list[str]]) -> None:
            assert groups == {"obs": ["proprio"]}
            if self.requires_kit:
                from external_test_kit_api import get_context

                get_context()
            self.renderer_at_finalize = self.renderer_cfg.renderer_type
            self.finalized = True
            events.append("finalized")

    bridge = ModuleType("external_runtime_test_bridge")
    bridge.events = events
    bridge.EnvCfg = EnvCfg
    bridge.config_path = "external_runtime_test_task:agent.yaml"
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    module_name = "external_runtime_test_task"
    (tmp_path / f"{module_name}.py").write_text(
        "import gymnasium as gym\n"
        "from external_runtime_test_bridge import EnvCfg, config_path, events\n"
        "events.append('registered')\n"
        "gym.register(id='External-Runtime-Test-v0', entry_point='unused:Env', "
        "kwargs={'env_cfg_entry_point': EnvCfg, 'dex_rl_entry_point_cfg': config_path})\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.delitem(sys.modules, "external_test_kit_api", raising=False)
    monkeypatch.setattr("dex_rl.task_configs.register_task_configs", lambda: None)
    kit_api = ModuleType("external_test_kit_api")
    kit_api.get_context = lambda: events.append("kit_api")

    class KitLauncher(isaaclab_isaacsim.app.KitLauncher):
        def __init__(self, args: dict[str, object]) -> None:
            self.device = "cpu"
            events.append("kit_started")
            monkeypatch.setitem(sys.modules, kit_api.__name__, kit_api)

        def close(self, exit_code: int = 0) -> None:
            events.append("kit_closed")

    monkeypatch.setattr(isaaclab_isaacsim.app, "KitLauncher", KitLauncher)

    def restart(executable: str, argv: list[str], environment: dict[str, str]) -> None:
        assert "finalized" not in events, "Kit-dependent finalization ran before startup"
        events.append("restart")
        raise KitRestart(environment)

    monkeypatch.setattr("dextrah.training.simulation_runtime.os.execvpe", restart)

    @contextmanager
    def launch(cfg: DirectRLEnvCfg | None, args: dict[str, object]) -> Iterator[None]:
        if cfg is None:
            with launch_public_simulation(cfg, args):
                yield
            return
        assert cfg.finalized
        _, kit_sources = isaaclab.app.validate_launch(cfg, args)
        assert bool(kit_sources) == ("kit_started" in events)
        events.append("launched")
        yield
        events.append("closed")

    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch)
    args = build_train_parser().parse_args(
        [
            "--task",
            "External-Runtime-Test-v0",
            "--task_module",
            module_name,
            "--algorithm",
            "ppo",
            "--num_envs",
            "2",
            "--seed",
            "43",
        ]
    )
    args.device = "cpu"
    args.enable_cameras = False
    yield args, config_path, events
    sys.modules.pop(module_name, None)
    gym.registry.pop(args.task, None)


def run_task(
    args: argparse.Namespace, tokens: list[str], monkeypatch: pytest.MonkeyPatch
) -> tuple[TrainingRunConfig, DirectRLEnvCfg, bool, OwnRunRecovery | None, RunAssets]:
    """Emulate the process boundary without launching Kit or a simulator."""
    with SimulationRuntime() as runtime:
        try:
            return prepare_training_environment(
                args, tokens, [], runtime, rank_offset=0, asset_roots={}
            )
        except KitRestart as restart:
            bootstrap = restart.environment["DEXTRAH_RESOLVED_KIT_LAUNCH"]
    monkeypatch.setenv("DEXTRAH_RESOLVED_KIT_LAUNCH", bootstrap)
    sys.modules.pop(args.task_module, None)
    gym.registry.pop(args.task, None)
    with SimulationRuntime() as runtime:
        return prepare_training_environment(
            args, tokens, [], runtime, rank_offset=0, asset_roots={}
        )


@pytest.mark.parametrize(
    "tokens,physics,renderer,kit",
    [
        (["renderer=rtx"], PhysxCfg, "isaac_rtx", True),
        (["presets=rtx"], PhysxCfg, "isaac_rtx", True),
        (["renderer=default"], PhysxCfg, "newton_warp", True),
        (["physics=newton_mjwarp", "renderer=rtx"], NewtonCfg, "ovrtx", False),
        (["physics=ovphysx", "renderer=rtx"], OvPhysxCfg, "ovrtx", False),
        (["physics=physx", "renderer=rtx"], OvPhysxCfg, "ovrtx", False),
        (["physics=newton_mjwarp", "renderer=ovrtx"], NewtonCfg, "ovrtx", False),
        (["physics=newton_mjwarp", "renderer=newton_renderer"], NewtonCfg, "newton_warp", False),
        (["physics=newton_mjwarp", "renderer=isaacsim_rtx"], NewtonCfg, "isaac_rtx", True),
        (["physics=newton_kamino", "renderer=rtx"], NewtonCfg, "ovrtx", False),
    ],
)
def test_runtime_uses_resolved_task_presets(
    task: Task,
    monkeypatch: pytest.MonkeyPatch,
    tokens: list[str],
    physics: type[NewtonCfg | PhysxCfg | OvPhysxCfg],
    renderer: str,
    kit: bool,
) -> None:
    args, _, events = task
    _, cfg, _, _, _ = run_task(args, tokens, monkeypatch)
    assert isinstance(cfg.sim.physics, physics)
    assert cfg.renderer_cfg.renderer_type == cfg.renderer_at_finalize == renderer
    assert ("kit_started" in events) is kit
    assert events == (
        [
            "registered",
            "restart",
            "kit_started",
            "registered",
            "finalized",
            "launched",
            "closed",
            "kit_closed",
        ]
        if kit
        else ["registered", "finalized", "launched", "closed"]
    )
    if "physics=newton_kamino" in tokens:
        assert isinstance(cfg.sim.physics.solver_cfg, KaminoPADMMSolverCfg)


@pytest.mark.parametrize("renderer", ["rtx", "default"])
def test_external_startup_does_not_guess_task_renderer(
    task: Task, monkeypatch: pytest.MonkeyPatch, renderer: str
) -> None:
    bridge = sys.modules["external_runtime_test_bridge"]

    @configclass
    class KitTaskCfg(bridge.EnvCfg):
        sim = SimulationCfg(physics=NewtonCfg(), visualizer_cfgs=[])
        renderer_cfg = KitRendererPresets()

    bridge.EnvCfg = KitTaskCfg
    args, _, events = task
    _, cfg, _, _, _ = run_task(args, [f"renderer={renderer}"], monkeypatch)
    assert isinstance(cfg.sim.physics, NewtonCfg)
    assert isinstance(cfg.renderer_cfg, IsaacRtxRendererCfg)
    assert "kit_started" in events


def test_requires_kit_resolves_auto_backends_and_allows_kit_finalizer(
    task: Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    args, _, events = task
    _, cfg, _, _, _ = run_task(
        args, ["physics=physx", "renderer=rtx", "env.requires_kit=true"], monkeypatch
    )
    assert isinstance(cfg.sim.physics, PhysxCfg)
    assert isinstance(cfg.renderer_cfg, IsaacRtxRendererCfg)
    assert events.index("kit_started") < events.index("kit_api") < events.index("finalized")


@pytest.mark.parametrize("backend", ["renderer=ovrtx", "physics=ovphysx"])
def test_task_kit_requirement_rejects_explicit_incompatible_backend(
    task: Task, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    args, _, events = task
    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch_public_simulation)
    with pytest.raises(ValueError, match="Invalid backend combination"):
        run_task(args, [backend, "env.requires_kit=true"], monkeypatch)
    assert "kit_started" not in events and "finalized" not in events


def test_task_kit_requirement_requires_a_boolean(
    task: Task,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, _, events = task
    with pytest.raises(TypeError, match="requires_kit must be a boolean"):
        run_task(args, ["env.requires_kit=7"], monkeypatch)
    assert "kit_started" not in events


@pytest.mark.parametrize("renderer", ["newton_renderer", "isaacsim_rtx"])
def test_registered_task_uses_the_same_runtime_sequence(
    task: Task, monkeypatch: pytest.MonkeyPatch, renderer: str
) -> None:
    args, config_path, events = task
    args.task_module = None
    bridge = sys.modules["external_runtime_test_bridge"]
    bridge.__file__ = str(config_path.parent / "bridge.py")

    def register(task_id: str) -> None:
        events.append("registered")
        gym.register(
            id=task_id,
            entry_point="unused:Env",
            kwargs={
                "env_cfg_entry_point": bridge.EnvCfg,
                "dex_rl_entry_point_cfg": "external_runtime_test_bridge:agent.yaml",
            },
        )

    def finalize(cfg: DirectRLEnvCfg) -> None:
        events.append("dextrah_finalize")
        cfg.finalize({"obs": ["proprio"]})

    monkeypatch.setattr("dextrah.envs.register_task", register)
    monkeypatch.setattr("dextrah.envs.finalize_env_cfg", finalize)
    monkeypatch.setattr(
        "dextrah.training.env_overrides.validate_env_override_keys", lambda *args: None
    )
    _, cfg, _, _, _ = run_task(args, ["physics=newton_mjwarp", f"renderer={renderer}"], monkeypatch)
    assert cfg.finalized
    assert events.index("dextrah_finalize") < events.index("launched")
    assert ("kit_started" in events) is (renderer == "isaacsim_rtx")


def test_programmatic_physics_override_is_rejected_before_finalization(
    task: Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    args, _, events = task
    args.physics = "newton_mjwarp"
    with pytest.raises(ValueError, match="--physics.*physics=<preset>"):
        run_task(args, ["physics=newton_mjwarp", "renderer=newton_renderer"], monkeypatch)
    assert events == ["registered"]


@pytest.mark.parametrize("selector,value", [("physics", "newton_mjwarp"), ("renderer", "ovrtx")])
@pytest.mark.parametrize("attached", [False, True])
def test_training_cli_rejects_backend_flags(
    selector: str, value: str, attached: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_train_parser()
    isaaclab.app.add_launcher_args(parser)
    add_camera_arg(parser)
    if attached:
        tokens = [f"--{selector}={value}"]
    else:
        tokens = [f"--{selector}", value]
    args, extra_args = parser.parse_known_args(["--task", "External-Runtime-Test-v0", *tokens])
    with pytest.raises(SystemExit) as error:
        validate_train_args(args, extra_args, parser)
    assert error.value.code == 2
    assert f"Unrecognized arguments: --{selector}" in capsys.readouterr().err


def test_undeclared_finalizer_kit_requirement_fails_before_restart(
    task: Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    args, _, events = task
    bridge = sys.modules["external_runtime_test_bridge"]

    @configclass
    class LateKitTaskCfg(bridge.EnvCfg):
        def finalize(self, groups: dict[str, list[str]]) -> None:
            super().finalize(groups)
            self.renderer_cfg = IsaacRtxRendererCfg()

    bridge.EnvCfg = LateKitTaskCfg
    with pytest.raises(ValueError, match=f"{args.task}.*requires_kit=True"):
        run_task(args, ["physics=newton_mjwarp", "renderer=newton_renderer"], monkeypatch)
    assert events == ["registered", "finalized"]


def test_external_pbt_resume_before_recipient_config_is_available(
    task: Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    args, config_path, events = task
    checkpoint = config_path.parent / "donor.pth"
    torch.save({}, checkpoint)  # written before runs recorded asset pins
    args.resume = str(checkpoint)
    with config_path.open("a") as stream:
        stream.write(
            "pbt: {enabled: true}\ntask_overrides: [physics=newton_mjwarp, renderer=newton_renderer]\n"
        )
    monkeypatch.setattr(
        "dex_rl.utils.checkpoint.load_run_config_for_resume",
        lambda checkpoint: pytest.fail("PBT adopted donor configuration"),
    )
    assert args.task not in gym.registry and args.config_path is None
    exp, cfg, _, _, _ = run_task(args, [], monkeypatch)
    assert exp.pbt["enabled"]
    assert cfg.renderer_cfg.renderer_type == "newton_warp"
    assert events == ["registered", "finalized", "launched", "closed"]


@pytest.mark.parametrize(
    "recorded,configured,cli,renderer",
    [
        ("ovrtx", None, None, "ovrtx"),
        ("isaacsim_rtx", "ovrtx", None, "ovrtx"),
        ("isaacsim_rtx", "ovrtx", "newton_renderer", "newton_warp"),
    ],
)
def test_resume_selectors_are_loaded_once_and_current_overrides_win(
    task: Task,
    monkeypatch: pytest.MonkeyPatch,
    recorded: str,
    configured: str | None,
    cli: str | None,
    renderer: str,
) -> None:
    args, config_path, _ = task
    args.resume = "wandb:<entity>/test/run"
    downloads = []

    def load_recorded(reference: str) -> dict[str, list[str]]:
        downloads.append(reference)
        return {"task_overrides": ["physics=newton_mjwarp", f"renderer={recorded}"]}

    monkeypatch.setattr("dex_rl.utils.checkpoint.load_run_config_for_resume", load_recorded)
    checkpoint = config_path.parent / "run.pth"
    torch.save({}, checkpoint)  # written before runs recorded asset pins
    monkeypatch.setattr(
        "dex_rl.utils.checkpoint.resolve_checkpoint", lambda reference: str(checkpoint)
    )
    if configured:
        with config_path.open("a") as stream:
            stream.write(f"task_overrides: [renderer={configured}]\n")
    exp, cfg, _, _, _ = run_task(args, [f"renderer={cli}"] if cli else [], monkeypatch)
    assert downloads == [args.resume]
    assert cfg.renderer_cfg.renderer_type == renderer
    assert "physics=newton_mjwarp" in exp.task_overrides


def test_registered_recipe_selectors_and_camera_requirements_are_seen(
    task: Task, monkeypatch: pytest.MonkeyPatch
) -> None:
    args, config_path, events = task
    config_path.write_text(
        "algorithm: ppo\nalgo_cfg: {gamma: 0.99}\npolicy: {requires_cameras: true}\n"
        "obs_groups: {obs: [proprio]}\nrollout_horizon: 16\n"
        "task_overrides: [physics=newton_mjwarp, renderer=ovrtx]\n"
    )
    _, cfg, _, _, _ = run_task(args, [], monkeypatch)
    assert args.enable_cameras
    assert cfg.renderer_cfg.renderer_type == "ovrtx"
    assert "kit_started" not in events


@pytest.mark.parametrize("requested", [False, True])
def test_training_runtime_receives_camera_flag(
    task: Task, monkeypatch: pytest.MonkeyPatch, requested: bool
) -> None:
    args, _, _ = task
    args.enable_cameras = requested
    received = []

    @contextmanager
    def launch(cfg: DirectRLEnvCfg, launcher_args: dict[str, object]) -> Iterator[None]:
        assert cfg.finalized
        received.append(launcher_args["enable_cameras"])
        yield

    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch)
    run_task(args, ["physics=newton_mjwarp", "renderer=newton_renderer"], monkeypatch)
    assert received == [requested]


def test_native_external_config_without_dextrah_renderer_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = DirectRLEnvCfg()
    cfg.sim.physics = NewtonCfg()
    cfg.sim.visualizer_cfgs = []
    assert not hasattr(cfg, "renderer_cfg")
    launched = []

    @contextmanager
    def launch(config: DirectRLEnvCfg, args: dict[str, object]) -> Iterator[None]:
        _, kit_sources = isaaclab.app.validate_launch(config, args)
        assert not kit_sources
        launched.append(config)
        yield

    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch)
    monkeypatch.setattr(
        "dextrah.training.simulation_runtime.os.execvpe",
        lambda *args: pytest.fail("native Newton config restarted for Kit"),
    )
    with SimulationRuntime() as runtime:
        runtime.launch(cfg, argparse.Namespace())
    assert launched == [cfg]
