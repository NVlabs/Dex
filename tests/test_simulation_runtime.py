"""Late config selection must not start Kit after loading native pip USD."""

import argparse
import atexit
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import isaaclab.app
import isaaclab_isaacsim.app
import pytest

from dextrah.training import simulation_runtime as runtime_module


@pytest.fixture
def finalized_cfg():
    return SimpleNamespace(
        renderer_cfg=SimpleNamespace(renderer_type="none"), sim=SimpleNamespace(device="cpu")
    )


def _validated(kit=False):
    return (), ("Kit consumer",) if kit else ()


@pytest.mark.parametrize("kit_visualizer", [False, True])
@pytest.mark.parametrize(
    "local_rank,jax_rank,visible_gpus,expected_device,exit_code",
    [(2, 0, 4, "cuda:2", 0), (2, 1, 4, "cuda:3", 7), (2, 0, 1, "cuda:0", 0)],
)
def test_bootstrap_uses_native_rank_and_resolved_viewer(
    monkeypatch: pytest.MonkeyPatch,
    kit_visualizer: bool,
    local_rank: int,
    jax_rank: int,
    visible_gpus: int,
    expected_device: str,
    exit_code: int,
) -> None:
    import isaaclab.app.sim_launcher as sim_launcher
    import isaaclab.utils.assets

    selected_devices = []
    launched_args = []
    closed = []

    class KitLauncher(isaaclab_isaacsim.app.KitLauncher):
        def __init__(self, args: dict[str, object]) -> None:
            self.device = args["device"]
            launched_args.append(args.copy())

        def close(self, exit_code: int = 0) -> None:
            closed.append(exit_code)

    monkeypatch.setattr(isaaclab_isaacsim.app, "KitLauncher", KitLauncher)
    monkeypatch.setattr(sim_launcher, "set_cuda_device", selected_devices.append)
    monkeypatch.setattr(sim_launcher.torch.cuda, "device_count", lambda: visible_gpus)
    monkeypatch.setattr(sim_launcher.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(isaaclab.utils.assets, "configure_storage_profile", lambda: None)
    monkeypatch.setenv("LOCAL_RANK", str(local_rank))
    monkeypatch.setenv("JAX_LOCAL_RANK", str(jax_rank))
    monkeypatch.setenv(
        runtime_module._BOOTSTRAP_ENV,
        json.dumps(
            {
                "distributed": True,
                "device": "cuda:0",
                "kit_visualizer": kit_visualizer,
                "enable_cameras": True,
            }
        ),
    )
    with runtime_module.SimulationRuntime() as runtime:
        assert selected_devices == [expected_device]
        assert len(launched_args) == 1
        assert launched_args[0]["device"] == expected_device
        assert launched_args[0]["kit_visualizer"] is kit_visualizer
        assert launched_args[0]["enable_cameras"] is True
        runtime.close(exit_code=exit_code)
    assert closed == [exit_code]


def test_kitless_runtime_closes_on_failure_without_exec(monkeypatch, finalized_cfg):
    events = []

    @contextmanager
    def launch(cfg, args):
        events.append(("launch", cfg))
        try:
            yield
        finally:
            events.append("closed")

    monkeypatch.setattr(isaaclab.app, "validate_launch", lambda cfg, args: _validated())
    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch)
    monkeypatch.setattr(runtime_module.os, "execvpe", lambda *args: pytest.fail("Kit-free exec"))
    with pytest.raises(ValueError, match="training failure"):
        with runtime_module.SimulationRuntime() as runtime:
            runtime.launch(finalized_cfg, argparse.Namespace())
            raise ValueError("training failure")
    assert events == [("launch", finalized_cfg), "closed"]


def test_finalized_runtime_reuses_bootstrapped_kit(monkeypatch: pytest.MonkeyPatch) -> None:
    import isaaclab.utils
    import isaaclab.utils.assets
    import isaaclab_isaacsim.app.kit_launcher as kit_launcher_module
    from isaaclab.sim import SimulationCfg
    from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
    from isaaclab_newton.physics import NewtonCfg

    events = []

    class KitLauncher(isaaclab_isaacsim.app.KitLauncher):
        def __init__(self, args: argparse.Namespace | dict[str, object]) -> None:
            self.device = "cpu"
            events.append("kit_started")

        def close(self, exit_code: int = 0) -> None:
            events.append(("kit_closed", exit_code))

    # The native launcher observes has_kit and borrows the early runtime.
    native_launcher = isaaclab_isaacsim.app.KitLauncher
    monkeypatch.setattr(isaaclab_isaacsim.app, "KitLauncher", KitLauncher)
    monkeypatch.setattr(isaaclab.utils, "has_kit", lambda: "kit_started" in events)
    monkeypatch.setattr(kit_launcher_module, "has_kit", lambda: "kit_started" in events)
    monkeypatch.setattr(isaaclab.utils.assets, "configure_storage_profile", lambda: None)
    monkeypatch.setattr(
        runtime_module.os, "execvpe", lambda *args: pytest.fail("early Kit restarted")
    )
    monkeypatch.setattr(
        kit_launcher_module, "_ensure_isaac_sim_available", lambda: pytest.fail("second Kit app")
    )
    cfg = SimpleNamespace(
        sim=SimulationCfg(physics=NewtonCfg(), visualizer_cfgs=[], device="cpu"),
        renderer_cfg=IsaacRtxRendererCfg(),
    )
    physics = cfg.sim.physics
    args = argparse.Namespace(device="cpu", kit_visualizer=False)
    monkeypatch.setenv(runtime_module._BOOTSTRAP_ENV, json.dumps(vars(args)))
    with runtime_module.SimulationRuntime() as runtime:
        monkeypatch.setattr(isaaclab_isaacsim.app, "KitLauncher", native_launcher)
        # Use the actual public validator and launcher: no second KitLauncher or
        # nested app owner may be created when Kit is already running.
        runtime.launch(cfg, args)
        assert cfg.sim.physics is physics
        assert events == ["kit_started"]
    assert events == ["kit_started", ("kit_closed", 0)]


@pytest.mark.parametrize(
    "launcher_args,expected_device",
    [({}, "cuda:2"), ({"device": None}, "cuda:2"), ({"device": "cuda:3"}, "cuda:3")],
)
def test_kit_resolution_reexecs_original_arguments_before_launch(
    monkeypatch: pytest.MonkeyPatch,
    finalized_cfg: SimpleNamespace,
    launcher_args: dict[str, str | None],
    expected_device: str,
) -> None:
    finalized_cfg.sim.device = "cuda:2"

    def validate(cfg, args):
        args.update(enable_cameras=True, kit_visualizer=True)
        return _validated(kit=True)

    monkeypatch.setattr(isaaclab.app, "validate_launch", validate)
    monkeypatch.setattr(
        isaaclab.app, "launch_simulation", lambda *args: pytest.fail("late Kit launch")
    )
    monkeypatch.setattr(
        runtime_module.sys, "orig_argv", ["python", "scripts/rl/train.py", "presets=rtx"]
    )
    monkeypatch.setattr(runtime_module.sys, "argv", ["mutated-by-hydra"])

    def execvpe(executable, argv, environment):
        saved_args = json.loads(environment[runtime_module._BOOTSTRAP_ENV])
        # Pytest may print failed-call arguments; never include inherited secrets.
        environment.clear()
        assert argv == [executable, "scripts/rl/train.py", "presets=rtx"]
        assert saved_args["enable_cameras"]
        assert saved_args["kit_visualizer"]
        assert saved_args["device"] == expected_device
        raise SystemExit(0)

    monkeypatch.setattr(runtime_module.os, "execvpe", execvpe)
    with pytest.raises(SystemExit):
        runtime_module.SimulationRuntime().launch(
            finalized_cfg, argparse.Namespace(**launcher_args)
        )


@pytest.fixture
def bootstrapped_runtime(monkeypatch):
    events = []
    launcher_args = {
        "kit_visualizer": True,
    }

    def app_launcher(args):
        events.append(("app", args.copy()))
        return SimpleNamespace(
            __exit__=lambda exc_type, exc, tb: events.append(("app_closed", exc.code))
        )

    @contextmanager
    def launch(cfg, args):
        events.append(("launch", cfg))
        try:
            yield
        finally:
            events.append("closed")

    monkeypatch.setenv(runtime_module._BOOTSTRAP_ENV, json.dumps(launcher_args))
    monkeypatch.setattr(runtime_module, "_start_kit", app_launcher)
    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch)
    monkeypatch.setattr(isaaclab.app, "validate_launch", lambda cfg, args: _validated(kit=True))
    runtime = runtime_module.SimulationRuntime()
    yield runtime, events, launcher_args
    runtime.close()


def test_bootstrap_consumes_marker_and_owns_early_kit(bootstrapped_runtime, finalized_cfg):
    runtime, events, launcher_args = bootstrapped_runtime
    with runtime:
        assert runtime_module._BOOTSTRAP_ENV not in runtime_module.os.environ
        runtime.launch(finalized_cfg, argparse.Namespace())
    assert events == [
        ("app", launcher_args),
        ("launch", finalized_cfg),
        "closed",
        ("app_closed", 0),
    ]


def test_bootstrapped_kit_still_rejects_config_drift(
    monkeypatch, bootstrapped_runtime, finalized_cfg
):
    runtime, events, _ = bootstrapped_runtime
    monkeypatch.setattr(isaaclab.app, "validate_launch", lambda cfg, args: _validated(kit=False))
    with pytest.raises(RuntimeError, match="Resolved runtime changed across Kit bootstrap"):
        with runtime:
            runtime.launch(finalized_cfg, argparse.Namespace())
    assert len(events) == 2
    assert events[-1] == ("app_closed", 1)


@pytest.mark.parametrize(
    "failure,exit_code",
    [
        (None, 0),
        (RuntimeError("training failed"), 1),
        (SystemExit(7), 7),
        (SystemExit("invalid config"), 1),
        (SystemExit(), 0),
        (KeyboardInterrupt(), 1),
    ],
)
def test_runtime_context_preserves_failure_status(
    bootstrapped_runtime, finalized_cfg, failure, exit_code
):
    runtime, events, _ = bootstrapped_runtime
    expected_error = pytest.raises(type(failure)) if failure is not None else nullcontext()
    with expected_error:
        with runtime:
            runtime.launch(finalized_cfg, argparse.Namespace())
            if failure is not None:
                raise failure
    assert events[-2:] == ["closed", ("app_closed", exit_code)]


def test_explicit_close_preserves_status_and_closes_only_once(bootstrapped_runtime, finalized_cfg):
    runtime, events, _ = bootstrapped_runtime
    runtime.launch(finalized_cfg, argparse.Namespace())
    runtime.close(exit_code=7)
    runtime.close()
    assert events[-2:] == ["closed", ("app_closed", 7)]
    assert sum(event[0] == "app_closed" for event in events) == 1


def test_context_cleanup_failure_closes_kit_with_failure_status(bootstrapped_runtime):
    runtime, events, _ = bootstrapped_runtime

    def fail_cleanup():
        raise RuntimeError("cleanup failed")

    runtime.callback(fail_cleanup)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        with runtime:
            pass
    assert events[-1] == ("app_closed", 1)


def test_graph_renderer_requires_kit_before_cameras_exist(monkeypatch):
    seen = []

    def validate(cfg, args):
        seen.append(args["require_kit"])
        return _validated(kit=args["require_kit"])

    monkeypatch.setattr(isaaclab.app, "validate_launch", validate)
    monkeypatch.setattr(
        runtime_module.os, "execvpe", lambda *args: (_ for _ in ()).throw(SystemExit())
    )
    cfg = SimpleNamespace(
        renderer_cfg=SimpleNamespace(renderer_type="isaac_rtx"), sim=SimpleNamespace(device="cpu")
    )
    with pytest.raises(SystemExit):
        runtime_module.SimulationRuntime().launch(cfg, argparse.Namespace())
    assert seen == [True]


def test_launcher_physics_override_is_rejected_before_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = SimpleNamespace(renderer_cfg=SimpleNamespace(renderer_type="newton_warp"))
    monkeypatch.setattr(
        isaaclab.app, "validate_launch", lambda *args: pytest.fail("validated override")
    )
    monkeypatch.setattr(
        isaaclab.app, "launch_simulation", lambda *args: pytest.fail("launched override")
    )
    with pytest.raises(ValueError, match="--physics.*physics=<preset>"):
        runtime_module.SimulationRuntime().launch(cfg, argparse.Namespace(physics="newton_mjwarp"))


@pytest.mark.parametrize(
    "args",
    [
        {"visualizer": "newton,kit"},
        {"experience": "custom.kit"},
        {"livestream": 1},
        {"require_kit": True},
    ],
)
def test_explicit_kit_requests_are_not_lost(monkeypatch, args):
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import NewtonCfg

    def restart(executable, argv, environment):
        environment.clear()
        raise SystemExit(0)

    monkeypatch.setattr(runtime_module.os, "execvpe", restart)
    cfg = SimpleNamespace(sim=SimulationCfg(physics=NewtonCfg(), device="cpu"))
    with pytest.raises(SystemExit, match="0"):
        runtime_module.SimulationRuntime().prepare(cfg, argparse.Namespace(**args))


@pytest.mark.parametrize("configured", [None, "1", "0"])
def test_ovrtx_launch_preserves_upstream_stage_selection(monkeypatch, configured):
    if configured is None:
        monkeypatch.delenv("ISAAC_LAB_OVRTX_USE_OVSTAGE", raising=False)
    else:
        monkeypatch.setenv("ISAAC_LAB_OVRTX_USE_OVSTAGE", configured)

    @contextmanager
    def launch(cfg, args):
        assert runtime_module.os.environ.get("ISAAC_LAB_OVRTX_USE_OVSTAGE") == configured
        yield

    monkeypatch.setattr(isaaclab.app, "validate_launch", lambda cfg, args: _validated())
    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch)
    cfg = SimpleNamespace(renderer_cfg=SimpleNamespace(renderer_type="ovrtx"))
    with runtime_module.SimulationRuntime() as runtime:
        runtime.launch(cfg, argparse.Namespace())


@pytest.mark.parametrize(
    "source,args,livestream,expected_kit",
    [
        ("none", {}, "0", False),
        ("none", {"visualizer": ["none"]}, "0", False),
        ("physics", {}, "0", True),
        ("camera", {}, "0", True),
        ("default", {}, "0", True),
        ("visualizer", {}, "0", True),
        ("visualizer", {"visualizer": ["none"]}, "0", False),
        ("none", {"visualizer": ["kit"]}, "0", True),
        ("none", {"visualizer": "newton,kit"}, "0", True),
        ("none", {"experience": "custom.kit"}, "0", True),
        ("none", {"livestream": 1}, "0", True),
        ("none", {}, "1", True),
        ("none", {"livestream": 0}, "1", False),
        ("none", {"require_kit": True}, "0", True),
    ],
)
def test_kit_preflight_agrees_with_public_launcher(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    args: dict[str, str | list[str] | int | bool | None],
    livestream: str,
    expected_kit: bool,
) -> None:
    import isaaclab.utils
    import isaaclab.utils.assets
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_isaacsim.app import KitLauncher
    from isaaclab_isaacsim.physics import PhysxCfg
    from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_visualizers.kit import KitBackendCfg

    cfg = SimpleNamespace(sim=SimulationCfg(physics=NewtonCfg(), visualizer_cfgs=[], device="cpu"))
    if source == "physics":
        cfg.sim.physics = PhysxCfg()
    elif source == "camera":
        cfg.camera = CameraCfg(prim_path="/camera", renderer_cfg=IsaacRtxRendererCfg())
    elif source == "default":
        cfg.sim.physics = None
    elif source == "visualizer":
        cfg.sim.visualizer_cfgs = [VisualizerCfg(backend=KitBackendCfg(), streaming_view=True)]

    class KitLaunchRequested(Exception):
        pass

    def before_native_startup(self, launcher_args):
        raise KitLaunchRequested

    monkeypatch.setenv("LIVESTREAM", livestream)
    monkeypatch.setattr(isaaclab.utils, "has_kit", lambda: False)
    monkeypatch.setattr(isaaclab.utils.assets, "configure_storage_profile", lambda: None)
    monkeypatch.setattr(KitLauncher, "__init__", before_native_startup)

    def restart(executable, argv, environment):
        saved_args = json.loads(environment[runtime_module._BOOTSTRAP_ENV])
        environment.clear()
        if source in ("camera", "visualizer"):
            assert saved_args["enable_cameras"]
        if source == "visualizer":
            assert saved_args["kit_visualizer"]
        raise KitLaunchRequested

    monkeypatch.setattr(runtime_module.os, "execvpe", restart)
    launcher_args = args.copy()
    expected_restart = pytest.raises(KitLaunchRequested) if expected_kit else nullcontext()
    with expected_restart:
        runtime_module.SimulationRuntime().prepare(cfg, argparse.Namespace(**launcher_args))
    # Exercise the installed public launcher's decision, stopping before native
    # startup: a post-launch has_kit assertion cannot prevent a USD-library crash.
    expected_launch = pytest.raises(KitLaunchRequested) if expected_kit else nullcontext()
    with expected_launch:
        with isaaclab.app.launch_simulation(cfg, launcher_args):
            pass


@pytest.mark.parametrize("backend", ["ovrtx", "ovphysx"])
def test_incompatible_kit_request_is_rejected_before_restart(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.renderers import OVRTXRendererCfg

    cfg = SimpleNamespace(
        sim=SimpleNamespace(physics=NewtonCfg()),
        renderer_cfg=SimpleNamespace(renderer_type="none"),
    )
    if backend == "ovrtx":
        cfg.renderer_cfg = OVRTXRendererCfg()
    elif backend == "ovphysx":
        cfg.sim.physics = OvPhysxCfg()
    monkeypatch.setattr(
        runtime_module.os, "execvpe", lambda *args: pytest.fail("restarted invalid runtime")
    )
    monkeypatch.setattr(
        isaaclab_isaacsim.app.KitLauncher,
        "__init__",
        lambda *args: pytest.fail("started Kit for invalid runtime"),
    )
    with runtime_module.SimulationRuntime() as runtime:
        with pytest.raises(ValueError, match="Invalid backend combination"):
            runtime.launch(cfg, argparse.Namespace(require_kit=True))


@pytest.mark.parametrize("launch_fails", [False, True])
def test_bootstrap_preserves_application_argv(monkeypatch, launch_fails):
    argv = ["train.py", "--kit_args", "--/app/asyncRendering=false", "presets=rtx"]
    monkeypatch.setattr(sys, "argv", argv.copy())
    first_parser = argparse.ArgumentParser()
    isaaclab.app.add_launcher_args(first_parser)
    first_args, first_hydra_args = first_parser.parse_known_args()
    assert first_args.kit_args == argv[2]
    assert first_hydra_args == ["presets=rtx"]
    # The public parser fused the split option on the first pass. Re-exec starts
    # with the original split sys.orig_argv, before that parser runs again.
    sys.argv = argv.copy()
    monkeypatch.setenv(
        runtime_module._BOOTSTRAP_ENV,
        json.dumps({"kit_args": first_args.kit_args, "device": "cpu", "kit_visualizer": False}),
    )

    def app_launcher(self, args):
        self.device = "cpu"
        # KitLauncher removes Kit argument values and replaces sys.argv during
        # startup. The application still has to parse these arguments afterwards.
        sys.argv = [argument for argument in sys.argv if argument != args["kit_args"]]
        if launch_fails:
            raise RuntimeError("Kit startup failed")

    class Exited(Exception):
        pass

    def exit_process(status):
        raise Exited(status)

    monkeypatch.setattr(isaaclab_isaacsim.app.KitLauncher, "__init__", app_launcher)
    monkeypatch.setattr(isaaclab_isaacsim.app.KitLauncher, "close", lambda *args, **kwargs: None)
    # A failed start ends the process with status 1 (see the subprocess test
    # below); here it stops this test instead, after sys.argv is restored.
    monkeypatch.setattr(runtime_module.os, "_exit", exit_process)
    expected_error = pytest.raises(Exited, match="^1$") if launch_fails else nullcontext()
    with expected_error:
        runtime_module.SimulationRuntime().close()
    assert sys.argv == argv
    restarted_parser = argparse.ArgumentParser()
    isaaclab.app.add_launcher_args(restarted_parser)
    restarted_args, restarted_hydra_args = restarted_parser.parse_known_args()
    assert restarted_args.kit_args == first_args.kit_args
    assert restarted_hydra_args == first_hydra_args


@pytest.mark.parametrize(
    "cfg",
    [
        SimpleNamespace(renderer_cfg=None),
        SimpleNamespace(renderer_cfg=SimpleNamespace()),
    ],
)
def test_runtime_rejects_unfinalized_renderer_before_scan(monkeypatch, cfg):
    monkeypatch.setattr(
        isaaclab.app,
        "validate_launch",
        lambda *args: pytest.fail("unfinalized renderer reached validation"),
    )
    with runtime_module.SimulationRuntime() as runtime:
        with pytest.raises(AttributeError, match="renderer_cfg|renderer_type"):
            runtime.launch(cfg, argparse.Namespace())


def test_bootstrap_import_failure_keeps_nonzero_process_status():
    result = subprocess.run(
        [sys.executable, __file__, "fail-before-main-handler"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "RuntimeError: failure before the main handler" in result.stderr
    assert result.returncode == 1, result.stderr


def _fail_before_main_handler():
    # Runs without Kit or a GPU context. The fake app reproduces Kit's immediate
    # fast-shutdown exit. The atexit hook copies the one KitLauncher.__init__
    # registers after starting Kit (close with the status of an unhandled
    # exception); it is inline there, so it cannot be driven without Kit.
    class App:
        def close(self, *, exit_code=0):
            os._exit(exit_code)

    app = App()

    def app_launcher(self, args):
        self.device = "cpu"
        atexit.register(
            lambda: app.close(exit_code=1 if getattr(sys, "last_exc", None) is not None else 0)
        )

    isaaclab_isaacsim.app.KitLauncher.__init__ = app_launcher
    isaaclab_isaacsim.app.KitLauncher.close = lambda self, exit_code=0: app.close(
        exit_code=exit_code
    )
    os.environ[runtime_module._BOOTSTRAP_ENV] = json.dumps(
        {"device": "cpu", "kit_visualizer": False}
    )
    # Entry points retain the runtime while importing the training modules.
    _runtime = runtime_module.SimulationRuntime()
    raise RuntimeError("failure before the main handler")


def test_failed_kit_start_ends_the_process_instead_of_hanging_in_shutdown():
    # Seen on a GPU that could not create a CUDA context: the half-started
    # Kit's automatic shutdown never returned, so the rank never exited and its
    # job's other ranks waited for it for a day. The stand-in exit handler
    # never returns either; the process must end with the error and status 1
    # without running it.
    result = subprocess.run(
        [sys.executable, __file__, "fail-kit-start"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "RuntimeError: Failed to create stream on device cuda:1" in result.stderr
    assert result.returncode == 1, result.stderr


def _fail_kit_start():
    def app_launcher(self, args):
        atexit.register(time.sleep, 3600)
        raise RuntimeError("Failed to create stream on device cuda:1")

    isaaclab_isaacsim.app.KitLauncher.__init__ = app_launcher
    os.environ[runtime_module._BOOTSTRAP_ENV] = json.dumps(
        {"device": "cpu", "kit_visualizer": False}
    )
    runtime_module.SimulationRuntime()


if __name__ == "__main__":
    {
        "fail-before-main-handler": _fail_before_main_handler,
        "fail-kit-start": _fail_kit_start,
    }[sys.argv[1]]()
