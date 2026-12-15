import os
import subprocess
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import pytest
import torch
from dex_rl.config import (
    EvaluationConfig,
    EvaluationVideoConfig,
    EvaluationViewportVideoConfig,
    ResolvedEvaluationSchedule,
    TrainingRunConfig,
)
from dex_rl.utils.evaluation import EvaluationResult

from dextrah.training.video import observer as video_observer
from dextrah.training.video import recorder as video_recorder_module
from dextrah.training.video import viewport_recorder as viewport_recorder_module
from dextrah.training.video.recorder import resolve_video_fps
from dextrah.training.video.viewport_recorder import ViewportVideoRecorder


class _ViewportEnv:
    def __init__(self) -> None:
        self.step_dt = 1.0 / 60.0
        self.render_mode = "rgb_array"
        # Distinct channels pin the RGB order the encoder receives.
        self.frame = np.empty((6, 8, 3), dtype=np.uint8)
        self.frame[...] = (10, 127, 240)
        self.render_calls = 0
        self.scene = SimpleNamespace(
            env_origins=torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [2.0, 3.0, 0.0],
                ]
            )
        )
        self.sim = _SimulationContext()
        self.sim.visualizers = [
            SimpleNamespace(
                cfg=SimpleNamespace(visualizer_type="kit"),
                render_rgb_array=self.capture_rgb,
                set_camera_view=self.sim.set_camera_view,
            )
        ]
        self.cfg = SimpleNamespace(
            viewer=SimpleNamespace(
                origin_type="env",
                env_index=1,
                eye=(1.0, 1.5, 0.75),
                lookat=(0.5, 0.0, 0.25),
                cam_prim_path="/OmniverseKit_Persp",
            )
        )

    def render(self) -> None:
        raise AssertionError("Viewport capture must use the public visualizer API")

    def capture_rgb(self) -> np.ndarray:
        self.render_calls += 1
        return self.frame.copy()


class _SimulationContext:
    def __init__(self) -> None:
        self.camera_views = []

    def render(self) -> None:
        pass

    def set_camera_view(self, *, eye, target) -> None:
        self.camera_views.append((eye, target))


class _FakeSegmentWriter:
    """Records what the recorder streams; the real encoder is covered in test_video_encoder.py."""

    def __init__(self, video_path: str, *, fps: float, ffmpeg_exe: str) -> None:
        self.video_path = video_path
        self.fps = fps
        self.ffmpeg_exe = ffmpeg_exe
        self.frames: list[np.ndarray] = []
        self.fail_commit = False
        self.committed = False
        self.aborted = False

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    def write(self, rgb: np.ndarray) -> None:
        self.frames.append(rgb.copy())

    def commit(self) -> None:
        if self.fail_commit:
            raise RuntimeError("ffmpeg failed")
        self.committed = True

    def abort(self) -> None:
        self.aborted = True


@pytest.fixture
def segments(monkeypatch) -> list[_FakeSegmentWriter]:
    """Every segment writer the viewport recorder opens, in order."""
    opened: list[_FakeSegmentWriter] = []

    def _open(*args, **kwargs) -> _FakeSegmentWriter:
        opened.append(_FakeSegmentWriter(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr("dextrah.training.video.segment_recorder.Mp4SegmentWriter", _open)
    return opened


def test_video_recorder_requires_valid_observation_cadence() -> None:
    env = _ViewportEnv()
    env.step_dt = 0.0
    with pytest.raises(ValueError, match="env.step_dt"):
        resolve_video_fps(env, recorder_name="test")


def test_h264_encoder_does_not_pipe_subprocess_output(tmp_path, monkeypatch) -> None:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    popen_calls = []
    real_popen = subprocess.Popen

    def _popen(command, **kwargs):
        popen_calls.append((command, kwargs))
        return real_popen(command, **kwargs)

    monkeypatch.setattr(video_recorder_module.subprocess, "Popen", _popen)

    writer = video_recorder_module.Mp4SegmentWriter(
        str(tmp_path / "video.mp4"), fps=60.0, ffmpeg_exe=ffmpeg_exe
    )
    writer.write(np.zeros((4, 6, 3), dtype=np.uint8))
    writer.commit()

    ((command, kwargs),) = popen_calls
    assert "-nostats" in command
    assert kwargs["stdout"] is subprocess.DEVNULL
    assert kwargs["stderr"] is not subprocess.PIPE


def test_failed_encoder_spawn_leaves_no_open_descriptor(tmp_path) -> None:
    writer = video_recorder_module.Mp4SegmentWriter(
        str(tmp_path / "video.mp4"), fps=60.0, ffmpeg_exe=str(tmp_path / "missing-ffmpeg")
    )
    open_descriptors = len(os.listdir("/proc/self/fd"))
    with pytest.raises(FileNotFoundError):
        writer.write(np.zeros((4, 6, 3), dtype=np.uint8))
    writer.abort()

    assert len(os.listdir("/proc/self/fd")) == open_descriptors
    assert list(tmp_path.iterdir()) == []


def test_viewport_recorder_records_one_plain_scene_stream(tmp_path, segments) -> None:
    recorder = ViewportVideoRecorder(
        _ViewportEnv(),
        save_dir=str(tmp_path),
        num_timesteps_to_record=-1,
        upload_to_wandb=False,
    )

    recorder.begin_recording()
    assert recorder.env.render_calls == 1
    expected_camera_view = ((3.0, 4.5, 0.75), (2.5, 3.0, 0.25))
    assert recorder.env.sim.camera_views == [expected_camera_view]
    recorder.capture_step()
    recorder.capture_step()
    video_path = recorder.end_recording(wandb_step=8)

    (segment,) = segments
    assert segment.committed
    assert video_path == segment.video_path
    assert video_path.endswith("latest/viewport_latest.mp4")
    assert len(segment.frames) == 2
    assert np.array_equal(segment.frames[0], recorder.env.frame)
    assert segment.fps == pytest.approx(60.0)
    assert segment.ffmpeg_exe == recorder.ffmpeg_exe


@pytest.mark.parametrize("reset_after_render", [False, True])
def test_viewport_capture_uses_current_physics_pose(
    tmp_path, segments, reset_after_render: bool
) -> None:
    env = _ViewportEnv()
    state = SimpleNamespace(physics_pose=0, rendered_pose=0)

    def synchronize() -> None:
        state.rendered_pose = state.physics_pose

    env.sim.render = synchronize
    env.sim.visualizers[0].render_rgb_array = lambda: np.full(
        (2, 2, 3), state.rendered_pose, dtype=np.uint8
    )
    recorder = ViewportVideoRecorder(
        env, save_dir=str(tmp_path), num_timesteps_to_record=1, upload_to_wandb=False
    )
    recorder.begin_recording()

    # Physics may advance without crossing a render boundary, or a reset may
    # change the pose after the step's scheduled render has already completed.
    state.physics_pose = 7
    if reset_after_render:
        env.sim.render()
        state.physics_pose = 2
    expected_pose = state.physics_pose
    recorder.capture_step()

    assert state.rendered_pose == state.physics_pose

    # Once the requested segment is full, no extra synchronization or capture.
    state.physics_pose = 9
    recorder.capture_step()
    assert state.rendered_pose != state.physics_pose
    recorder.end_recording(wandb_step=1)
    assert len(segments[0].frames) == 1
    assert np.all(segments[0].frames[0] == expected_pose)


def test_viewport_warmup_synchronizes_the_initial_reset_pose(tmp_path) -> None:
    env = _ViewportEnv()
    state = SimpleNamespace(physics_pose=5, rendered_pose=0)

    def synchronize() -> None:
        state.rendered_pose = state.physics_pose

    env.sim.render = synchronize
    recorder = ViewportVideoRecorder(
        env, save_dir=str(tmp_path), num_timesteps_to_record=1, upload_to_wandb=False
    )
    recorder.begin_recording()

    assert state.rendered_pose == state.physics_pose


def test_viewport_recorder_requires_kit_visualizer(tmp_path) -> None:
    env = _ViewportEnv()
    env.sim.visualizers = []

    with pytest.raises(ValueError, match="exactly one Kit visualizer"):
        ViewportVideoRecorder(
            env,
            save_dir=str(tmp_path),
            num_timesteps_to_record=-1,
            upload_to_wandb=False,
        )


def test_empty_viewport_segment_can_be_retried(tmp_path) -> None:
    recorder = ViewportVideoRecorder(
        _ViewportEnv(),
        save_dir=str(tmp_path),
        num_timesteps_to_record=-1,
        upload_to_wandb=False,
    )

    recorder.begin_recording()
    with pytest.raises(RuntimeError, match="No frames were written"):
        recorder.end_recording(wandb_step=1)
    assert list((tmp_path / "latest").iterdir()) == []

    recorder.begin_recording()
    recorder.capture_step()
    video_path = recorder.end_recording(wandb_step=2)

    assert sorted(path.name for path in (tmp_path / "latest").iterdir()) == ["viewport_latest.mp4"]
    assert os.path.getsize(video_path) > 0


def test_failed_capture_aborts_segment_and_allows_restart(tmp_path, segments) -> None:
    env = _ViewportEnv()
    recorder = ViewportVideoRecorder(
        env, save_dir=str(tmp_path), num_timesteps_to_record=-1, upload_to_wandb=False
    )
    recorder.begin_recording()
    recorder.capture_step()
    env.frame = np.zeros((6, 8), dtype=np.uint8)

    with pytest.raises(ValueError, match="HWC uint8 RGB or RGBA"):
        recorder.capture_step()

    assert segments[0].aborted and not segments[0].committed
    with pytest.raises(RuntimeError, match="No recording segment is active"):
        recorder.end_recording(wandb_step=1)
    env.frame = np.zeros((6, 8, 4), dtype=np.uint8)
    recorder.begin_recording()
    recorder.capture_step()
    recorder.end_recording(wandb_step=2)
    assert segments[1].committed
    assert segments[1].frames[0].shape == (6, 8, 3)


def test_failed_encode_aborts_segment_and_allows_restart(tmp_path, segments) -> None:
    recorder = ViewportVideoRecorder(
        _ViewportEnv(), save_dir=str(tmp_path), num_timesteps_to_record=-1, upload_to_wandb=False
    )
    recorder.begin_recording()
    recorder.capture_step()
    segments[0].fail_commit = True

    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        recorder.end_recording(wandb_step=1)

    assert segments[0].aborted
    recorder.begin_recording()
    recorder.capture_step()
    recorder.end_recording(wandb_step=2)
    assert segments[1].committed


def test_failed_segment_keeps_the_previous_video(tmp_path) -> None:
    env = _ViewportEnv()
    recorder = ViewportVideoRecorder(
        env, save_dir=str(tmp_path), num_timesteps_to_record=-1, upload_to_wandb=False
    )
    recorder.begin_recording()
    recorder.capture_step()
    recorder.capture_step()
    video_path = recorder.end_recording(wandb_step=1)
    with open(video_path, "rb") as video:
        previous = video.read()

    recorder.begin_recording()
    recorder.capture_step()
    env.frame = np.zeros((7, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="frame shape changed"):
        recorder.capture_step()

    with open(video_path, "rb") as video:
        assert video.read() == previous
    assert sorted(path.name for path in (tmp_path / "latest").iterdir()) == ["viewport_latest.mp4"]


def test_viewport_recorder_restores_world_camera_after_warmup(tmp_path) -> None:
    env = _ViewportEnv()
    env.cfg.viewer.origin_type = "world"
    recorder = ViewportVideoRecorder(
        env,
        save_dir=str(tmp_path),
        num_timesteps_to_record=-1,
        upload_to_wandb=False,
    )

    recorder.begin_recording()

    assert env.render_calls == 1
    assert env.sim.camera_views == [
        (
            env.cfg.viewer.eye,
            env.cfg.viewer.lookat,
        )
    ]


def test_all_evaluation_videos_log_under_shared_video_namespace(monkeypatch) -> None:
    logs = []

    class _FakeWandb:
        run = object()

        @staticmethod
        def Video(path, *, format):
            return (path, format)

        @staticmethod
        def log(values, *, step):
            logs.append((values, step))

    monkeypatch.setattr(video_recorder_module, "_WANDB_AVAILABLE", True)
    monkeypatch.setattr(video_recorder_module, "wandb", _FakeWandb)

    video_recorder_module.log_videos_to_wandb(
        {
            "obs_env_0": "/tmp/obs.mp4",
            "viewport": "/tmp/viewport.mp4",
        },
        step=9,
        recorder_name="test",
    )

    assert logs == [
        (
            {
                "Video/obs_env_0": ("/tmp/obs.mp4", "mp4"),
                "Video/viewport": ("/tmp/viewport.mp4", "mp4"),
            },
            9,
        )
    ]


def test_evaluation_observer_drives_viewport_recorder(tmp_path, segments) -> None:
    observer = video_observer.EvaluationVideoObserver(
        _ViewportEnv(),
        duration_steps=3,
        config=EvaluationVideoConfig(
            enabled=True,
            type="viewport",
            upload_to_wandb=False,
        ),
    )
    observer.start(str(tmp_path))
    observer.before_evaluation(training_epoch=2)
    for step in range(3):
        observer.after_env_step(SimpleNamespace(env_steps=step + 1))
    observer.after_evaluation(
        training_epoch=2,
        result=EvaluationResult(
            episode_returns=[],
            episode_lengths=[],
            info_sums={},
            info_counts={},
            tracked_episode_sums={},
            env_steps=3,
            elapsed_seconds=1.0,
        ),
    )

    assert len(segments[-1].frames) == 3
    assert segments[-1].committed


def test_observer_close_discards_an_interrupted_segment(tmp_path, segments) -> None:
    observer = video_observer.EvaluationVideoObserver(
        _ViewportEnv(),
        duration_steps=3,
        config=EvaluationVideoConfig(enabled=True, type="viewport", upload_to_wandb=False),
    )
    observer.close()
    observer.start(str(tmp_path))
    observer.before_evaluation(training_epoch=1)
    observer.after_env_step(SimpleNamespace(env_steps=1))

    observer.close()

    assert segments[0].aborted and not segments[0].committed
    observer.before_evaluation(training_epoch=2)


@pytest.mark.parametrize("visualizer_cfgs", [[], None])
def test_apply_viewport_config_overrides_only_declared_fields(visualizer_cfgs) -> None:
    viewer = SimpleNamespace(
        resolution=(1920, 1080),
        origin_type="env",
        env_index=4,
        eye=(1.0, 1.0, 1.0),
        lookat=(0.0, 0.0, 0.0),
    )
    env_cfg = SimpleNamespace(
        viewer=viewer,
        sim=SimpleNamespace(visualizer_cfgs=visualizer_cfgs),
    )

    video_observer.apply_evaluation_viewport_config(
        env_cfg,
        EvaluationViewportVideoConfig(
            resolution=(640, 360),
            env_index=2,
            eye=(2.0, 1.0, 0.5),
        ),
        num_envs=3,
    )

    assert viewer.resolution == (640, 360)
    assert viewer.origin_type == "env"
    assert viewer.env_index == 2
    assert viewer.eye == (2.0, 1.0, 0.5)
    assert viewer.lookat == (0.0, 0.0, 0.0)
    assert env_cfg.sim.visualizer_cfgs[0].window_width == 640
    assert env_cfg.sim.visualizer_cfgs[0].window_height == 360


def test_apply_viewport_config_rejects_out_of_range_env() -> None:
    env_cfg = SimpleNamespace(
        viewer=SimpleNamespace(
            resolution=(640, 480),
            origin_type="env",
            env_index=0,
            eye=(1.0, 1.0, 1.0),
            lookat=(0.0, 0.0, 0.0),
        ),
        sim=SimpleNamespace(visualizer_cfgs=[]),
    )

    with pytest.raises(ValueError, match="env_index=3.*num_envs=3"):
        video_observer.apply_evaluation_viewport_config(
            env_cfg,
            EvaluationViewportVideoConfig(origin_type="env", env_index=3),
            num_envs=3,
        )


def test_apply_viewport_config_rejects_unsupported_inherited_origin() -> None:
    env_cfg = SimpleNamespace(
        viewer=SimpleNamespace(
            resolution=(640, 480),
            origin_type="asset_root",
            env_index=0,
            eye=(1.0, 1.0, 1.0),
            lookat=(0.0, 0.0, 0.0),
        ),
        sim=SimpleNamespace(visualizer_cfgs=[]),
    )

    with pytest.raises(ValueError, match="origin_type.*asset_root"):
        video_observer.apply_evaluation_viewport_config(
            env_cfg,
            EvaluationViewportVideoConfig(),
            num_envs=3,
        )


@pytest.mark.parametrize(
    ("inherited", "override", "named"),
    [
        ((640, 480), (641, 360), r"evaluation\.video\.viewport\.resolution is 641x360"),
        ((640, 480), (640, 361), r"evaluation\.video\.viewport\.resolution is 640x361"),
        ((641, 480), None, r"env's viewer\.resolution .* is 641x480"),
        ((0, 480), None, r"env's viewer\.resolution .* is 0x480"),
    ],
)
def test_apply_viewport_config_rejects_a_size_the_encoder_cannot_take(
    inherited, override, named
) -> None:
    env_cfg = SimpleNamespace(
        viewer=SimpleNamespace(
            resolution=inherited,
            origin_type="env",
            env_index=0,
            eye=(1.0, 1.0, 1.0),
            lookat=(0.0, 0.0, 0.0),
        ),
        sim=SimpleNamespace(visualizer_cfgs=[]),
    )
    config = EvaluationViewportVideoConfig(resolution=override)

    with pytest.raises(ValueError, match=named):
        video_observer.apply_evaluation_viewport_config(env_cfg, config, num_envs=3)
    assert env_cfg.sim.visualizer_cfgs == []


def test_make_evaluation_video_observer_uses_resolved_duration() -> None:
    exp = SimpleNamespace(
        evaluation=EvaluationConfig(
            enabled=True,
            frequency_episodes=2.0,
            duration_episodes=0.05,
            video=EvaluationVideoConfig(
                enabled=True,
                type="viewport",
                upload_to_wandb=False,
            ),
        ),
        evaluation_schedule=ResolvedEvaluationSchedule(
            frequency_steps=120,
            duration_steps=3,
            early_steps=(),
            rollout_horizon=1,
            episode_length_steps=60,
        ),
    )

    observer = video_observer.make_evaluation_video_observer(_ViewportEnv(), exp)

    assert observer is not None
    assert observer.duration_steps == 3


def test_disabled_video_needs_no_recorder_or_evaluation_schedule() -> None:
    exp = TrainingRunConfig(evaluation=EvaluationConfig(video=EvaluationVideoConfig(enabled=False)))
    assert video_observer.make_evaluation_video_observer(_ViewportEnv(), exp) is None


class _FakeSettings:
    """Kit settings stub that records every write to the RTX color switch."""

    def __init__(self, *, disable_color_render: bool) -> None:
        self.values = {viewport_recorder_module.DISABLE_COLOR_RENDER_SETTING: disable_color_render}
        self.writes: list[bool] = []

    def get(self, path: str, default=None):
        return self.values.get(path, default)

    def set(self, path: str, value: bool) -> None:
        self.values[path] = value
        self.writes.append(value)

    @property
    def color_render_disabled(self) -> bool:
        return self.values[viewport_recorder_module.DISABLE_COLOR_RENDER_SETTING]


@pytest.mark.parametrize("abort", [False, True], ids=["end", "abort"])
def test_viewport_segment_turns_color_rendering_on_for_depth_only_scenes(
    tmp_path, segments, monkeypatch, abort: bool
) -> None:
    # Isaac Lab leaves RTX color rendering off process-wide once a headless depth-only camera
    # spawned, and the viewport renders black until the switch is cleared again.
    settings = _FakeSettings(disable_color_render=True)
    monkeypatch.setattr("isaaclab.app.settings_manager.get_settings_manager", lambda: settings)
    env = _ViewportEnv()
    black = np.zeros_like(env.frame)
    env.sim.visualizers[0].render_rgb_array = lambda: (
        black.copy() if settings.color_render_disabled else env.frame.copy()
    )
    recorder = ViewportVideoRecorder(
        env, save_dir=str(tmp_path), num_timesteps_to_record=-1, upload_to_wandb=False
    )

    recorder.begin_recording()
    recorder.capture_step()
    if abort:
        recorder.abort_recording()
    else:
        recorder.end_recording(wandb_step=1)

    (segment,) = segments
    assert np.array_equal(segment.frames[0], env.frame)
    assert settings.writes == [False, True]
    assert settings.color_render_disabled


def test_viewport_segment_leaves_an_enabled_color_render_alone(
    tmp_path, segments, monkeypatch
) -> None:
    settings = _FakeSettings(disable_color_render=False)
    monkeypatch.setattr("isaaclab.app.settings_manager.get_settings_manager", lambda: settings)
    recorder = ViewportVideoRecorder(
        _ViewportEnv(), save_dir=str(tmp_path), num_timesteps_to_record=-1, upload_to_wandb=False
    )

    recorder.begin_recording()
    recorder.capture_step()
    recorder.end_recording(wandb_step=1)

    assert settings.writes == []


def test_viewport_segment_restores_color_rendering_when_a_capture_fails(
    tmp_path, segments, monkeypatch
) -> None:
    settings = _FakeSettings(disable_color_render=True)
    monkeypatch.setattr("isaaclab.app.settings_manager.get_settings_manager", lambda: settings)
    env = _ViewportEnv()
    # The warm-up capture succeeds, the first recorded capture returns a frame without channels.
    frames = iter([env.frame.copy(), np.zeros((6, 8), dtype=np.uint8)])
    env.sim.visualizers[0].render_rgb_array = lambda: next(frames)
    recorder = ViewportVideoRecorder(
        env, save_dir=str(tmp_path), num_timesteps_to_record=-1, upload_to_wandb=False
    )

    recorder.begin_recording()
    with pytest.raises(ValueError, match="HWC uint8"):
        recorder.capture_step()

    (segment,) = segments
    assert segment.aborted
    assert settings.writes == [False, True]


def test_viewport_segment_restores_color_rendering_when_the_warmup_fails(
    tmp_path, segments, monkeypatch
) -> None:
    settings = _FakeSettings(disable_color_render=True)
    monkeypatch.setattr("isaaclab.app.settings_manager.get_settings_manager", lambda: settings)
    env = _ViewportEnv()

    def fail() -> np.ndarray:
        raise RuntimeError("render product unavailable")

    env.sim.visualizers[0].render_rgb_array = fail
    recorder = ViewportVideoRecorder(
        env, save_dir=str(tmp_path), num_timesteps_to_record=-1, upload_to_wandb=False
    )

    with pytest.raises(RuntimeError, match="render product unavailable"):
        recorder.begin_recording()

    assert segments == []
    assert settings.writes == [False, True]
