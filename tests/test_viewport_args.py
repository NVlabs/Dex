from argparse import ArgumentParser, Namespace

import pytest

from dextrah.training.video.viewport_args import enable_viewport_capture


@pytest.fixture
def sim_cfg():
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import NewtonCfg

    return SimulationCfg(physics=NewtonCfg(), visualizer_cfgs=[], device="cpu")


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (None, "kit"),
        ("none", "kit"),
        ("kit", "kit"),
        ("viser", "viser,kit"),
        ("viser,kit", "viser,kit"),
        (["none"], "kit"),
        (["viser"], "viser,kit"),
    ],
)
def test_capture_enables_kit_before_launch_without_losing_other_visualizers(
    requested, expected, capsys, sim_cfg
) -> None:
    args = Namespace(visualizer=requested, enable_cameras=False)
    enable_viewport_capture(args, sim_cfg)
    assert args.visualizer == expected
    assert args.enable_cameras
    assert ("overrides visualizer=none" in capsys.readouterr().out) == (
        requested in ("none", ["none"])
    )
    enable_viewport_capture(args, sim_cfg)
    assert args.visualizer == expected


def test_explicit_none_from_isaaclab_parser_enables_kit_and_reports_override(
    capsys, sim_cfg
) -> None:
    from isaaclab.app import add_launcher_args

    parser = ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args(["--visualizer=none"])
    assert args.visualizer == ["none"]
    enable_viewport_capture(args, sim_cfg)
    assert args.visualizer == "kit"
    assert "overrides visualizer=none" in capsys.readouterr().out
    assert args.enable_cameras


@pytest.mark.parametrize(
    "requested,expected_headless", [(None, True), ("none", True), ("viser", True), ("kit", False)]
)
def test_capture_preserves_interactive_intent(requested, expected_headless, monkeypatch, sim_cfg):
    monkeypatch.delenv("HEADLESS", raising=False)
    args = Namespace(visualizer=requested, enable_cameras=False)
    enable_viewport_capture(args, sim_cfg)
    kit = next(cfg for cfg in sim_cfg.visualizer_cfgs if cfg.backend.visualizer_type == "kit")
    assert kit.headless is expected_headless


@pytest.mark.parametrize("distributed_flag", ["distributed", "multi_gpu"])
@pytest.mark.parametrize("rank", ["1", "8"])
def test_nonrecording_rank_preserves_original_render_requirements(
    distributed_flag, rank, monkeypatch, sim_cfg
):
    monkeypatch.setenv("RANK", rank)
    monkeypatch.setenv("LOCAL_RANK", "0")
    args = Namespace(
        visualizer=None, headless=True, enable_cameras=False, **{distributed_flag: True}
    )
    original = vars(args).copy()
    enable_viewport_capture(args, sim_cfg)
    assert vars(args) == original
    assert sim_cfg.visualizer_cfgs == []


@pytest.mark.parametrize("has_gui", [False, True])
def test_capture_config_matches_launched_app(has_gui):
    from types import SimpleNamespace

    from isaaclab.app.settings_manager import get_settings_manager

    from dextrah.training.video.viewport_recorder import configure_viewport_capture

    cfg = SimpleNamespace(
        sim=SimpleNamespace(visualizer_cfgs=None),
        viewer=SimpleNamespace(
            resolution=(64, 64), eye=(1, 1, 1), lookat=(0, 0, 0), origin_type="env", env_index=0
        ),
    )
    settings = get_settings_manager()
    launched = settings.get("/isaaclab/has_gui")
    # The Kit launcher publishes this setting when it starts the app.
    settings.set("/isaaclab/has_gui", has_gui)
    try:
        configure_viewport_capture(cfg)
    finally:
        settings.set("/isaaclab/has_gui", launched)
    assert cfg.sim.visualizer_cfgs[0].headless is (not has_gui)


@pytest.mark.parametrize(
    "origin_type,expected_origin,expected_path",
    [
        ("world", "world", None),
        ("env", "env", None),
        ("asset_root", "asset", "robot"),
        ("asset_body", "asset", "robot/wrist"),
    ],
)
def test_capture_translates_legacy_origins_without_replacing_visualizers(
    origin_type: str, expected_origin: str, expected_path: str | None
) -> None:
    from types import SimpleNamespace

    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_visualizers.kit import KitBackendCfg
    from isaaclab_visualizers.viser import ViserBackendCfg

    from dextrah.training.video.viewport_recorder import configure_viewport_capture

    kit = VisualizerCfg(backend=KitBackendCfg(), headless=False, focal_length=35.0)
    other = VisualizerCfg(backend=ViserBackendCfg())
    viewer = SimpleNamespace(
        resolution=(320, 240),
        eye=(1, 2, 3),
        lookat=(0, 0, 1),
        origin_type=origin_type,
        env_index=3,
        asset_name="robot",
        body_name="wrist",
    )
    cfg = SimpleNamespace(sim=SimpleNamespace(visualizer_cfgs=[other, kit]), viewer=viewer)

    configure_viewport_capture(cfg)

    assert cfg.sim.visualizer_cfgs == [other, kit]
    assert kit.backend.origin_type == expected_origin
    assert kit.backend.origin_track_path == expected_path
    assert kit.backend.origin_env_index == 3
    assert kit.eye == viewer.eye
    assert kit.lookat == viewer.lookat
    assert kit.window.size == viewer.resolution
    assert kit.headless is False
    assert kit.focal_length == 35.0


@pytest.mark.parametrize(
    "origin_type,asset_name,body_name,missing_field",
    [
        ("asset_root", None, None, "asset_name"),
        ("asset_root", "", None, "asset_name"),
        ("asset_body", None, "wrist", "asset_name"),
        ("asset_body", "robot", None, "body_name"),
        ("asset_body", "robot", "", "body_name"),
    ],
)
def test_capture_rejects_incomplete_asset_tracking(
    origin_type: str, asset_name: str | None, body_name: str | None, missing_field: str
) -> None:
    from types import SimpleNamespace

    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_visualizers.kit import KitBackendCfg

    from dextrah.training.video.viewport_recorder import configure_viewport_capture

    cfg = SimpleNamespace(
        sim=SimpleNamespace(visualizer_cfgs=[VisualizerCfg(backend=KitBackendCfg())]),
        viewer=SimpleNamespace(
            resolution=(64, 64),
            eye=(1, 1, 1),
            lookat=(0, 0, 0),
            origin_type=origin_type,
            env_index=0,
            asset_name=asset_name,
            body_name=body_name,
        ),
    )
    with pytest.raises(ValueError, match=f"{origin_type}.*viewer.{missing_field}"):
        configure_viewport_capture(cfg)


@pytest.mark.parametrize(
    "cli,headless_env,headless_config,expected",
    [
        ([], "0", False, True),
        (["--visualizer=none"], "0", False, True),
        (["--visualizer=kit"], "0", False, False),
        (["--visualizer=kit"], "0", True, True),
        (["--visualizer=kit"], "1", False, True),
    ],
)
def test_capture_uses_actual_launcher_headless_resolution(
    cli, headless_env, headless_config, expected, monkeypatch, sim_cfg
):
    import isaaclab_isaacsim.app.kit_launcher
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_isaacsim.app import KitLauncher
    from isaaclab_visualizers.kit import KitBackendCfg

    class Resolved(Exception):
        pass

    def stop_after_camera_resolution(self, launcher_args):
        assert self._headless is expected
        assert self._enable_cameras
        raise Resolved

    monkeypatch.setenv("HEADLESS", headless_env)
    monkeypatch.delenv("LIVESTREAM", raising=False)
    monkeypatch.delenv("XR", raising=False)
    monkeypatch.setattr(isaaclab_isaacsim.app.kit_launcher, "has_kit", lambda: False)
    monkeypatch.setattr(
        isaaclab_isaacsim.app.kit_launcher, "_ensure_isaac_sim_available", lambda: None
    )
    # Viewport settings are resolved right after headless and camera settings.
    monkeypatch.setattr(KitLauncher, "_resolve_viewport_settings", stop_after_camera_resolution)
    parser = ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args(cli)
    sim_cfg.visualizer_cfgs = [VisualizerCfg(backend=KitBackendCfg(), headless=headless_config)]
    enable_viewport_capture(args, sim_cfg)
    # Exercise native selection and headless resolution without starting Kit.
    with pytest.raises(Resolved):
        with launch_simulation(sim_cfg, args):
            pass
    assert args.enable_cameras
