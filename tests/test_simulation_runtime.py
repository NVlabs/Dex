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
import pytest

from dextrah.training import simulation_runtime as runtime_module


@pytest.fixture
def finalized_cfg():
    return SimpleNamespace(renderer_cfg=SimpleNamespace(renderer_type="none"))


def _scan(kit=False, **kwargs):
    return SimpleNamespace(
        needs_kit=kit,
        has_ovrtx=False,
        has_ovphysx_physics=False,
        has_kit_camera=kit,
        visualizer_intent={
            "has_any_visualizers": False,
            "has_kit_visualizer": False,
            "has_kit_streaming_view": False,
        },
        **kwargs,
    )


def test_kitless_runtime_closes_on_failure_without_exec(monkeypatch, finalized_cfg):
    events = []

    @contextmanager
    def launch(cfg, args):
        events.append(("launch", cfg))
        try:
            yield
        finally:
            events.append("closed")

    monkeypatch.setattr(isaaclab.app, "scan", lambda cfg, args: _scan())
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
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_physx.app import kit_launcher
    from isaaclab_physx.renderers import IsaacRtxRendererCfg

    events = []

    class AppLauncher:
        def __init__(self, args: argparse.Namespace | dict[str, object]) -> None:
            events.append("kit_started")
            self.app = SimpleNamespace(
                close=lambda *, exit_code=0: events.append(("kit_closed", exit_code))
            )

    monkeypatch.setitem(isaaclab.app.__dict__, "AppLauncher", AppLauncher)
    monkeypatch.setattr(isaaclab.utils, "has_kit", lambda: "kit_started" in events)
    monkeypatch.setattr(isaaclab.utils.assets, "configure_storage_profile", lambda: None)
    monkeypatch.setattr(
        runtime_module.os, "execvpe", lambda *args: pytest.fail("early Kit restarted")
    )
    # The launcher's native start sits just below its has_kit() reuse branch.
    monkeypatch.setattr(
        kit_launcher, "_ensure_isaac_sim_available", lambda: pytest.fail("second Kit app")
    )
    physics = NewtonCfg()
    cfg = SimpleNamespace(
        sim=SimpleNamespace(physics=physics, visualizer_cfgs=[], device="cpu"),
        renderer_cfg=IsaacRtxRendererCfg(),
    )
    args = argparse.Namespace(device="cpu")
    monkeypatch.setenv(runtime_module._BOOTSTRAP_ENV, json.dumps(vars(args)))
    with runtime_module.SimulationRuntime() as runtime:
        # Use the actual public scanner and launcher: no second Kit app may be
        # started when Kit is already running.
        runtime.launch(cfg, args)
        assert cfg.sim.physics is physics
        assert events == ["kit_started"]
    assert events == ["kit_started", ("kit_closed", 0)]


def test_kit_resolution_reexecs_original_arguments_before_launch(monkeypatch, finalized_cfg):
    config_scan = _scan(kit=True)
    config_scan.visualizer_intent.update(has_any_visualizers=True, has_kit_visualizer=True)
    monkeypatch.setattr(isaaclab.app, "scan", lambda cfg, args: config_scan)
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
        assert saved_args["visualizer_intent"] == config_scan.visualizer_intent
        raise SystemExit(0)

    monkeypatch.setattr(runtime_module.os, "execvpe", execvpe)
    with pytest.raises(SystemExit):
        runtime_module.SimulationRuntime().launch(finalized_cfg, argparse.Namespace())


@pytest.fixture
def bootstrapped_runtime(monkeypatch):
    events = []
    launcher_args = {
        "headless": True,
        "visualizer_intent": {"has_any_visualizers": True, "has_kit_visualizer": True},
    }

    def app_launcher(args):
        events.append(("app", args.copy()))
        return SimpleNamespace(
            app=SimpleNamespace(
                close=lambda *, exit_code=0: events.append(("app_closed", exit_code))
            )
        )

    @contextmanager
    def launch(cfg, args):
        events.append(("launch", cfg))
        try:
            yield
        finally:
            events.append("closed")

    monkeypatch.setenv(runtime_module._BOOTSTRAP_ENV, json.dumps(launcher_args))
    monkeypatch.setattr(isaaclab.app, "AppLauncher", app_launcher)
    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch)
    monkeypatch.setattr(isaaclab.app, "scan", lambda cfg, args: _scan(kit=True))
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
    monkeypatch.setattr(isaaclab.app, "scan", lambda cfg, args: _scan(kit=False))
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

    def scan(cfg, args):
        seen.append(args["require_kit"])
        return _scan()

    monkeypatch.setattr(isaaclab.app, "scan", scan)
    monkeypatch.setattr(
        runtime_module.os, "execvpe", lambda *args: (_ for _ in ()).throw(SystemExit())
    )
    cfg = SimpleNamespace(renderer_cfg=SimpleNamespace(renderer_type="isaac_rtx"))
    with pytest.raises(SystemExit):
        runtime_module.SimulationRuntime().launch(cfg, argparse.Namespace())
    assert seen == [True]


def test_launcher_physics_override_is_rejected_before_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = SimpleNamespace(renderer_cfg=SimpleNamespace(renderer_type="newton_warp"))
    monkeypatch.setattr(isaaclab.app, "scan", lambda *args: pytest.fail("scanned override"))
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
def test_explicit_kit_requests_are_not_lost(args):
    assert runtime_module._needs_kit(_scan(), args)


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

    monkeypatch.setattr(isaaclab.app, "scan", lambda cfg, args: _scan())
    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch)
    cfg = SimpleNamespace(renderer_cfg=SimpleNamespace(renderer_type="ovrtx"))
    with runtime_module.SimulationRuntime() as runtime:
        runtime.launch(cfg, argparse.Namespace())


@pytest.mark.parametrize(
    "source,args,livestream,expected_kit",
    [
        ("none", {}, "0", False),
        ("none", {"visualizer": []}, "0", False),
        ("physics", {}, "0", True),
        ("camera", {}, "0", True),
        ("default", {}, "0", True),
        ("visualizer", {}, "0", True),
        ("visualizer", {"visualizer": []}, "0", False),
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
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_physx.app import KitLauncher
    from isaaclab_physx.physics import PhysxCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg
    from isaaclab_visualizers.kit import KitVisualizerCfg

    cfg = SimpleNamespace(sim=SimpleNamespace(physics=NewtonCfg(), visualizer_cfgs=[]))
    if source == "physics":
        cfg.sim.physics = PhysxCfg()
    elif source == "camera":
        cfg.camera = CameraCfg(prim_path="/camera", renderer_cfg=IsaacRtxRendererCfg())
    elif source == "default":
        cfg.sim.physics = None
    elif source == "visualizer":
        cfg.sim.visualizer_cfgs = [KitVisualizerCfg(streaming_view=True)]

    class KitLaunchRequested(Exception):
        pass

    def before_native_startup(self, launcher_args):
        raise KitLaunchRequested

    monkeypatch.setenv("LIVESTREAM", livestream)
    monkeypatch.setattr(isaaclab.utils, "has_kit", lambda: False)
    monkeypatch.setattr(isaaclab.utils.assets, "configure_storage_profile", lambda: None)
    monkeypatch.setattr(KitLauncher, "__init__", before_native_startup)

    launcher_args = args.copy()
    config_scan = isaaclab.app.scan(cfg, launcher_args)
    assert runtime_module._needs_kit(config_scan, launcher_args) is expected_kit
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
    from isaaclab_physx.app import KitLauncher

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
        KitLauncher, "__init__", lambda *args: pytest.fail("started Kit for invalid runtime")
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
    monkeypatch.setenv(runtime_module._BOOTSTRAP_ENV, json.dumps({"kit_args": first_args.kit_args}))

    def app_launcher(self, args):
        # AppLauncher removes Kit argument values and replaces sys.argv during
        # startup. The application still has to parse these arguments afterwards.
        sys.argv = [argument for argument in sys.argv if argument != args["kit_args"]]
        if launch_fails:
            raise RuntimeError("Kit startup failed")
        self.app = SimpleNamespace(close=lambda **kwargs: None)

    class Exited(Exception):
        pass

    def exit_process(status):
        raise Exited(status)

    monkeypatch.setattr(isaaclab.app.AppLauncher, "__init__", app_launcher)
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
        isaaclab.app, "scan", lambda *args: pytest.fail("unfinalized renderer reached scan")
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

    def app_launcher(args):
        atexit.register(
            lambda: app.close(exit_code=1 if getattr(sys, "last_exc", None) is not None else 0)
        )
        return SimpleNamespace(app=app)

    isaaclab.app.AppLauncher = app_launcher
    os.environ[runtime_module._BOOTSTRAP_ENV] = "{}"
    runtime_module.SimulationRuntime()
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
    def app_launcher(args):
        atexit.register(time.sleep, 3600)
        raise RuntimeError("Failed to create stream on device cuda:1")

    isaaclab.app.AppLauncher = app_launcher
    os.environ[runtime_module._BOOTSTRAP_ENV] = "{}"
    runtime_module.SimulationRuntime()


if __name__ == "__main__":
    {
        "fail-before-main-handler": _fail_before_main_handler,
        "fail-kit-start": _fail_kit_start,
    }[sys.argv[1]]()
