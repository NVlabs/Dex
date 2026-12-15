"""Record real program outputs without Kit."""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from dex_rl.config import EvaluationObservationVideoConfig, EvaluationVideoConfig
from dex_tensors.engine import Node, NodeCfg, OutTensor, Ref, build, external

from dextrah.nodes.camera_rig import NoCameraMaskCfg
from dextrah.training.video import observation_recorder as recording
from dextrah.training.video import segment_recorder
from dextrah.training.video.observer import EvaluationVideoObserver
from tests.test_evaluation_video import _FakeSegmentWriter


class ImageNode(Node):
    def __init__(self, cfg: NodeCfg, *, source: Ref) -> None:
        self.source = source
        self.out = OutTensor()
        self.calls = 0

    def compute(self) -> None:
        self.calls += 1
        self.out = self.source.clone()


@dataclass(kw_only=True)
class ImageCfg(NodeCfg):
    class_type = ImageNode


def video_config(**fields: object) -> EvaluationObservationVideoConfig:
    """Observation video settings recording both of the fixtures' two environments."""
    return EvaluationObservationVideoConfig(**{"num_envs_to_record": 2, **fields})


def environment(
    *,
    alias: str | None = None,
    conflicting_alias: bool = False,
    packed: bool = False,
    image_key: str = "img_left",
    reward_keys: tuple[str, ...] = ("reward",),
    stacked_reward: bool = False,
) -> SimpleNamespace:
    with build("video") as graph:
        source = external("images", shape=(2, 3, 4, 6), dtype=torch.float32)
        left = ImageCfg().make(source=source)
        wrist = ImageCfg().make(source=source)
        reward_source = external("reward", shape=(2,), dtype=torch.float32)
        reward = ImageCfg().make(source=reward_source)

    def observations() -> tuple[
        dict[str, torch.Tensor | dict[str, torch.Tensor]], dict[str, torch.Tensor]
    ]:
        policy = {image_key: left.out, "img_wrist": wrist.out}
        auxiliary = {}
        if alias is not None:
            policy[alias] = left.out
            auxiliary[alias] = wrist.out if conflicting_alias else left.out
        return {"policy": left.out if packed else policy}, auxiliary

    def rewards() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        value = torch.stack([reward.out, reward.out], -1) if stacked_reward else reward.out.clone()
        return reward.out, {key: value for key in reward_keys}

    program = graph.program(get_observations=observations, get_rewards=rewards)
    source.set(torch.full((2, 3, 4, 6), 0.25))
    reward_source.set(torch.tensor([1.0, 2.0]))
    program.setup()
    program.get_observations()
    _, extras = program.get_rewards()
    return SimpleNamespace(
        program=program,
        num_envs=2,
        step_dt=0.1,
        source=source,
        left=left,
        extras=extras,
        cfg=SimpleNamespace(cameras={}),
    )


@pytest.fixture
def writers(monkeypatch: pytest.MonkeyPatch) -> list[_FakeSegmentWriter]:
    opened = []

    def create(video_path: str, *, fps: float, ffmpeg_exe: str) -> _FakeSegmentWriter:
        writer = _FakeSegmentWriter(video_path, fps=fps, ffmpeg_exe=ffmpeg_exe)
        opened.append(writer)
        return writer

    monkeypatch.setattr(segment_recorder, "Mp4SegmentWriter", create)
    return opened


@pytest.mark.parametrize(
    "alias,conflicting",
    [
        ("sharpa_tactile_anchor_xyz", False),
        ("sharpa_tactile_anchor_xyz", True),
        ("img_left", False),
    ],
)
def test_unselected_or_agreeing_aliases_record_normally(
    tmp_path: Path,
    writers: list[_FakeSegmentWriter],
    alias: str,
    conflicting: bool,
) -> None:
    recorder = recording.ObservationVideoRecorder(
        environment(alias=alias, conflicting_alias=conflicting),
        save_dir=str(tmp_path),
        num_timesteps_to_record=1,
        upload_to_wandb=False,
        config=video_config(image_keys=["img_left"]),
    )
    recorder.begin_recording()
    recorder.capture_step()
    recorder.end_recording(wandb_step=1)
    np.testing.assert_array_equal(writers[0].frames[0][24:28, :6], 64)


def test_selected_conflicting_alias_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ambiguous.*img_left"):
        recording.ObservationVideoRecorder(
            environment(alias="img_left", conflicting_alias=True),
            save_dir=str(tmp_path),
            num_timesteps_to_record=1,
            upload_to_wandb=False,
            config=video_config(image_keys=["img_left"]),
        )


@pytest.mark.parametrize("packed", [False, True])
def test_no_policy_images_names_viewport_alternative(tmp_path: Path, packed: bool) -> None:
    with pytest.raises(ValueError, match="evaluation.video.type=viewport"):
        recording.ObservationVideoRecorder(
            environment(packed=packed, alias="mask_left" if packed else None),
            save_dir=str(tmp_path),
            num_timesteps_to_record=1,
            upload_to_wandb=False,
            config=video_config(modality_priority=["mask"]),
        )


def test_unknown_modality_names_bad_config(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported modality.*rgp"):
        recording.ObservationVideoRecorder(
            environment(),
            save_dir=str(tmp_path),
            num_timesteps_to_record=1,
            upload_to_wandb=False,
            config=video_config(modality_priority=["rgp"]),
        )


def depth_camera(depth_clip_far: float) -> SimpleNamespace:
    """The camera record fields the recorder reads: its rendered outputs and depth clip."""
    return SimpleNamespace(
        data_types=("depth",), mask=NoCameraMaskCfg(), depth_clip_far=depth_clip_far
    )


def depth_environment() -> SimpleNamespace:
    with build("depth_video") as graph:
        source = external("depth", shape=(2, 1, 4, 6), dtype=torch.float32)
        left = ImageCfg().make(source=source)
        right = ImageCfg().make(source=source)

    def observations() -> dict[str, dict[str, torch.Tensor]]:
        return {"policy": {"depth_left": left.out, "depth_right": right.out}}

    program = graph.program(get_observations=observations)
    source.set(torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 4.0]).expand(2, 1, 4, 6).clone())
    program.get_observations()
    return SimpleNamespace(
        program=program,
        num_envs=2,
        step_dt=0.1,
        extras={},
        cfg=SimpleNamespace(
            cameras={
                "left": depth_camera(2.0),
                "right": depth_camera(4.0),
            }
        ),
    )


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("refresh", [False, True])
def test_depth_display_uses_each_camera_range_without_mutating_policy(
    tmp_path: Path,
    writers: list[_FakeSegmentWriter],
    explicit: bool,
    refresh: bool,
) -> None:
    env = depth_environment()
    policy = env.program.get_observations()["policy"]
    before = {key: value.clone() for key, value in policy.items()}
    recorder = recording.ObservationVideoRecorder(
        env,
        save_dir=str(tmp_path),
        num_timesteps_to_record=2,
        upload_to_wandb=False,
        config=video_config(
            image_keys=["depth_left", "depth_right"] if explicit else None,
            render_every_step=refresh,
        ),
    )
    recorder.begin_recording()
    recorder.capture_step()
    recorder.capture_step()
    recorder.end_recording(wandb_step=1)
    expected = np.array([0, 64, 128, 191, 255, 255, 0, 32, 64, 96, 128, 255])
    for writer in writers:
        for frame in writer.frames:
            np.testing.assert_array_equal(
                frame[24:28, :12], np.broadcast_to(expected[None, :, None], (4, 12, 3))
            )
    for key, value in policy.items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_depth_missing_camera_fails_at_construction(tmp_path: Path) -> None:
    env = depth_environment()
    del env.cfg.cameras["left"]
    with pytest.raises(ValueError, match="'depth_left'.*depth output of any camera stream.*right"):
        recording.ObservationVideoRecorder(
            env,
            save_dir=str(tmp_path),
            num_timesteps_to_record=1,
            upload_to_wandb=False,
            config=video_config(),
        )


def test_depth_display_range_rebinds_at_next_segment(
    tmp_path: Path,
    writers: list[_FakeSegmentWriter],
) -> None:
    env = depth_environment()
    recorder = recording.ObservationVideoRecorder(
        env,
        save_dir=str(tmp_path),
        num_timesteps_to_record=1,
        upload_to_wandb=False,
        config=video_config(image_keys=["depth_left"], num_envs_to_record=1),
    )
    recorder.begin_recording()
    recorder.capture_step()
    recorder.end_recording(wandb_step=1)
    replacement = depth_environment()
    replacement.cfg.cameras["left"].depth_clip_far = 4.0
    env.program = replacement.program
    env.cfg = replacement.cfg
    recorder.begin_recording()
    recorder.capture_step()
    recorder.end_recording(wandb_step=2)
    assert writers[0].frames[0][24, 3, 0] == 191
    assert writers[1].frames[0][24, 3, 0] == 96


def test_custom_recorder_fails_before_start() -> None:
    with pytest.raises(ValueError, match="recorder_type.*unsupported"):
        EvaluationVideoObserver(
            environment(),
            duration_steps=1,
            config=EvaluationVideoConfig(
                observations=EvaluationObservationVideoConfig(
                    recorder_type="unused.CustomRecorder",
                )
            ),
        )


def test_observer_records_both_views_owned_pixels_limits_and_repeated_segments(
    tmp_path: Path, writers
) -> None:
    env = environment()
    observer = EvaluationVideoObserver(
        env,
        duration_steps=3,
        config=EvaluationVideoConfig(
            enabled=True,
            num_timesteps_to_record=2,
            upload_to_wandb=False,
            observations=EvaluationObservationVideoConfig(num_envs_to_record=2),
        ),
    )
    observer.start(str(tmp_path))
    observer.before_evaluation(training_epoch=1)
    observer.after_env_step(SimpleNamespace(env_steps=2))
    env.source.set(torch.ones((2, 3, 4, 6)))
    env.program.get_observations()
    observer.after_env_step(SimpleNamespace(env_steps=4))
    observer.after_env_step(SimpleNamespace(env_steps=6))
    observer.after_evaluation(training_epoch=1, result=None)
    assert len(writers) == 2
    assert all(w.committed and len(w.frames) == 2 and w.fps == 10 for w in writers)
    np.testing.assert_array_equal(writers[0].frames[0][24:28, :12], 64)
    np.testing.assert_array_equal(writers[0].frames[1][24:28, :12], 255)
    observer.before_evaluation(training_epoch=2)
    observer.close()
    assert all(w.aborted for w in writers[2:])


@pytest.mark.parametrize("refresh", [False, True])
def test_recording_only_refreshes_selected_images_when_requested(
    tmp_path: Path, writers: list[_FakeSegmentWriter], refresh: bool
) -> None:
    env = environment()
    recorder = recording.ObservationVideoRecorder(
        env,
        save_dir=str(tmp_path),
        num_timesteps_to_record=-1,
        upload_to_wandb=False,
        config=video_config(image_keys=["img_left"], render_every_step=refresh),
    )
    recorder.begin_recording()
    calls = env.left.calls
    env.source.set(torch.ones((2, 3, 4, 6)))
    recorder.capture_step()
    assert env.left.calls == calls + int(refresh)
    np.testing.assert_array_equal(writers[0].frames[0][24:28, :6], 255 if refresh else 64)
    recorder.abort_recording()


def test_unknown_image_fails_before_segment(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="undeclared image_keys"):
        recording.ObservationVideoRecorder(
            environment(),
            save_dir=str(tmp_path),
            num_timesteps_to_record=2,
            upload_to_wandb=False,
            config=video_config(image_keys=["missing"]),
        )


def test_encoder_failure_aborts_all_streams(
    tmp_path: Path, writers: list[_FakeSegmentWriter]
) -> None:
    recorder = recording.ObservationVideoRecorder(
        environment(),
        save_dir=str(tmp_path),
        num_timesteps_to_record=2,
        upload_to_wandb=False,
        config=video_config(),
    )
    recorder.begin_recording()
    recorder.capture_step()
    writers[0].fail_commit = True
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        recorder.end_recording(wandb_step=1)
    assert all(w.aborted for w in writers)
    recorder.begin_recording()
    recorder.capture_step()
    recorder.end_recording(wandb_step=2)
    assert all(w.committed for w in writers[2:])


def test_capture_failure_releases_reward_history_and_allows_restart(
    tmp_path: Path, writers: list[_FakeSegmentWriter]
) -> None:
    env = environment()
    recorder = recording.ObservationVideoRecorder(
        env,
        save_dir=str(tmp_path),
        num_timesteps_to_record=2,
        upload_to_wandb=False,
        config=video_config(reward_component_keys=["reward"]),
    )
    recorder.begin_recording()
    with pytest.raises(RuntimeError, match="already active"):
        recorder.begin_recording()
    recorder.capture_step()
    env.extras["reward"][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        recorder.capture_step()
    assert all(w.aborted for w in writers)
    assert recorder.history == [] and recorder.refs == {} and recorder.depth_ranges == {}
    with pytest.raises(RuntimeError, match="No recording segment"):
        recorder.capture_step()
    env.extras["reward"][0] = 3.0
    recorder.begin_recording()
    recorder.capture_step()
    assert recorder.history == [{"reward": [3.0]}, {"reward": [2.0]}]
    recorder.end_recording(wandb_step=2)
    assert all(w.committed and len(w.frames) == 1 for w in writers[2:])
    assert recorder.history == [] and recorder.refs == {}


@pytest.mark.parametrize("failing", [(0,), (0, 1)])
def test_failed_encoder_cleanup_still_stops_the_other_streams(
    tmp_path: Path, writers: list[_FakeSegmentWriter], failing: tuple[int, ...]
) -> None:
    recorder = recording.ObservationVideoRecorder(
        environment(),
        save_dir=str(tmp_path),
        num_timesteps_to_record=2,
        upload_to_wandb=False,
        config=video_config(),
    )
    recorder.begin_recording()

    def fail_abort() -> None:
        raise OSError("partial file is busy")

    for index in failing:
        writers[index].abort = fail_abort
    with pytest.raises(ExceptionGroup, match="cleanup failed") as raised:
        recorder.abort_recording()
    assert len(raised.value.exceptions) == len(failing)
    assert all(w.aborted for i, w in enumerate(writers) if i not in failing)
    recorder.begin_recording()
    recorder.capture_step()
    recorder.end_recording(wandb_step=1)
    assert all(w.committed for w in writers[2:])


def test_image_without_environment_batch_axis_names_shapes(tmp_path: Path) -> None:
    env = environment()
    env.num_envs = 3
    with pytest.raises(ValueError, match=r"needs shape \(num_envs=3, \.\.\.\).*got \(2, 3, 4, 6\)"):
        recording.ObservationVideoRecorder(
            env,
            save_dir=str(tmp_path),
            num_timesteps_to_record=1,
            upload_to_wandb=False,
            config=video_config(),
        )


def test_empty_reward_components_read_no_reward_declaration(
    tmp_path: Path, writers: list[_FakeSegmentWriter]
) -> None:
    env = environment()
    del env.program.warmup_returns["get_rewards"]
    recorder = recording.ObservationVideoRecorder(
        env,
        save_dir=str(tmp_path),
        num_timesteps_to_record=1,
        upload_to_wandb=False,
        config=video_config(reward_component_keys=[]),
    )
    recorder.begin_recording()
    recorder.capture_step()
    recorder.end_recording(wandb_step=1)
    assert all(w.committed and len(w.frames) == 1 for w in writers)


def test_reward_traces_and_upload(
    tmp_path: Path, writers: list[_FakeSegmentWriter], monkeypatch: pytest.MonkeyPatch
) -> None:
    uploads = []
    monkeypatch.setattr(
        segment_recorder,
        "log_videos_to_wandb",
        lambda files, **kwargs: uploads.append((files, kwargs)),
    )
    env = environment()
    recorder = recording.ObservationVideoRecorder(
        env,
        save_dir=str(tmp_path),
        num_timesteps_to_record=-1,
        upload_to_wandb=True,
        config=video_config(reward_component_keys=["reward"]),
    )
    recorder.begin_recording()
    recorder.capture_step()
    env.extras["reward"] *= 2
    recorder.capture_step()
    assert recorder.history == [{"reward": [1.0, 2.0]}, {"reward": [2.0, 4.0]}]
    files = recorder.end_recording(wandb_step=7)
    assert set(files) == {"obs_env_0", "obs_env_1"}
    assert uploads[0][1]["step"] == 7


def test_every_reward_label_sits_above_the_traces(
    tmp_path: Path, writers: list[_FakeSegmentWriter]
) -> None:
    keys = tuple(f"reward_{j}" for j in range(11))
    env = environment(reward_keys=keys)
    recorder = recording.ObservationVideoRecorder(
        env,
        save_dir=str(tmp_path),
        num_timesteps_to_record=-1,
        upload_to_wandb=False,
        config=video_config(num_envs_to_record=1, reward_component_keys=list(keys)),
    )
    recorder.begin_recording()
    recorder.capture_step()
    for key in keys:
        env.extras[key] *= 2
    recorder.capture_step()
    frame = writers[0].frames[-1].any(axis=2)
    legend_top = 4 + recording.CAMERA_LABEL_PX  # Below the 4 px tall fixture images.
    traces_top = legend_top + len(keys) * recording.REWARD_LABEL_PX
    last_label = frame[traces_top - recording.REWARD_LABEL_PX : traces_top]
    assert last_label.any(), "the eleventh reward label is off the canvas"
    # Right of the labels only the traces draw, and rising rewards end at their peak.
    traces = np.nonzero(frame[legend_top:, frame.shape[1] // 2 :].any(axis=1))[0] + legend_top
    assert traces.min() >= traces_top, "the traces overlap the reward labels"
    assert traces.min() <= traces_top + recording.TRACE_MARGIN_PX, "the trace peak is not drawn"


def test_rgb_formats_and_nonfinite_refusal() -> None:
    rgb = torch.tensor([10, 127, 240], dtype=torch.uint8).expand(4, 6, 3)
    np.testing.assert_array_equal(recording.image_rgb(rgb, "raw"), rgb.numpy())
    assert recording.image_rgb(torch.ones(1, 4, 6), "mask").shape == (4, 6, 3)
    with pytest.raises(ValueError, match="non-finite"):
        recording.image_rgb(torch.full((3, 4, 6), float("nan")), "rgb")


def test_real_mp4_contains_named_camera_panels(tmp_path: Path) -> None:
    env = environment()
    recorder = recording.ObservationVideoRecorder(
        env,
        save_dir=str(tmp_path),
        num_timesteps_to_record=2,
        upload_to_wandb=False,
        config=video_config(num_envs_to_record=1),
    )
    recorder.begin_recording()
    recorder.capture_step()
    recorder.capture_step()
    files = recorder.end_recording(wandb_step=0)
    result = subprocess.run(
        [
            recorder.ffmpeg_exe,
            "-v",
            "error",
            "-i",
            files["obs_env_0"],
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(2, 28, 320, 3)
    # H.264 is lossy; the unscaled camera interiors should retain their intensity.
    np.testing.assert_allclose(frames[:, 25:27, 1:11], 64, atol=8)
    assert not list(tmp_path.rglob("*.partial"))


def test_program_swap_rebinds_images_at_next_segment(
    tmp_path: Path, writers: list[_FakeSegmentWriter]
) -> None:
    env = environment()
    recorder = recording.ObservationVideoRecorder(
        env,
        save_dir=str(tmp_path),
        num_timesteps_to_record=1,
        upload_to_wandb=False,
        config=video_config(num_envs_to_record=1),
    )
    replacement = environment()
    replacement.source.set(torch.ones((2, 3, 4, 6)))
    replacement.program.get_observations()
    env.program = replacement.program
    recorder.begin_recording()
    recorder.capture_step()
    np.testing.assert_array_equal(writers[0].frames[0][24:28, :12], 255)
    recorder.abort_recording()


def test_more_recorded_than_simulated_environments_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="num_envs_to_record=3 exceeds num_envs=2"):
        recording.ObservationVideoRecorder(
            environment(),
            save_dir=str(tmp_path),
            num_timesteps_to_record=1,
            upload_to_wandb=False,
            config=EvaluationObservationVideoConfig(num_envs_to_record=3),
        )


@pytest.mark.parametrize(
    "keys,stacked,match",
    [
        (["success"], False, r"reward_component_keys: 'success' is not.*declared: \['reward'\]"),
        (["reward"], True, "reward_component_keys: 'reward' must be a scalar or per-env tensor"),
    ],
)
def test_reward_components_are_checked_against_declared_rewards_at_construction(
    tmp_path: Path, keys: list[str], stacked: bool, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        recording.ObservationVideoRecorder(
            environment(stacked_reward=stacked),
            save_dir=str(tmp_path),
            num_timesteps_to_record=1,
            upload_to_wandb=False,
            config=video_config(reward_component_keys=keys),
        )


def test_program_swap_rechecks_reward_components_at_next_segment(
    tmp_path: Path, writers: list[_FakeSegmentWriter]
) -> None:
    env = environment()
    recorder = recording.ObservationVideoRecorder(
        env,
        save_dir=str(tmp_path),
        num_timesteps_to_record=1,
        upload_to_wandb=False,
        config=video_config(reward_component_keys=["reward"]),
    )
    # The swapped-in task no longer declares the trace; the stale live extra must not hide it.
    env.program = environment(reward_keys=("success",)).program
    assert "reward" in env.extras
    with pytest.raises(ValueError, match="'reward' is not.*declared: \\['success'\\]"):
        recorder.begin_recording()
    assert writers == []
