"""The retina sampler node: the foveated image a deployed policy samples out of its camera's
whole lens frame at its gaze."""

import math

import pytest
import torch
from dex_tensors.engine import ExternalInput, build, external

from dextrah.nodes.retina_sampler import RetinaSamplerNode, RetinaSamplerNodeCfg
from dextrah.program.bases import Info
from dextrah.sensors.foveated import FisheyeCalibration
from dextrah.sensors.retina_sampler import RetinaSampler

pytest.importorskip("fovi")

N, RES = 2, 16
# An ideal equidistant fisheye seeing 80 deg off its axis: 2 deg per pixel on a 60 x 96 frame.
LENS_HW = (60, 96)
LENS: FisheyeCalibration = {
    "model": "fisheye",
    "image_size": LENS_HW,
    "intrinsics": (90.0 / math.pi, 90.0 / math.pi, (LENS_HW[1] - 1) / 2, (LENS_HW[0] - 1) / 2),
    "distortion": (0.0, 0.0, 0.0, 0.0),
    "max_angle_deg": 80.0,
}


def _cfg(**overrides: object) -> RetinaSamplerNodeCfg:
    fields = dict(
        camera_model=LENS, cmf_a_deg=5.0, foveated_res=RES, pool_enabled=True, pool_res_mult=2
    )
    return RetinaSamplerNodeCfg(**{**fields, **overrides})


def _lens_frames() -> torch.Tensor:
    """Each env's lens frame: pixel (row, column) holds (column + 1, row + 1, 200 + env)."""
    height, width = LENS_HW
    rows = torch.arange(1, height + 1, dtype=torch.uint8)[:, None].expand(height, width)
    columns = torch.arange(1, width + 1, dtype=torch.uint8)[None, :].expand(height, width)
    return torch.stack(
        [torch.stack((columns, rows, torch.full_like(rows, 200 + env)), dim=-1) for env in range(N)]
    )


def _sampler() -> tuple[ExternalInput, ExternalInput, RetinaSamplerNode]:
    with build("retina", info=Info(N, "cpu")) as graph:
        frame = external("frame", shape=(N, *LENS_HW, 3), dtype=torch.uint8)
        gaze = external("gaze_angles_deg", shape=(N, 2))
        node = _cfg().make(frame=frame, gaze_angles_deg=gaze)
    assert isinstance(node, RetinaSamplerNode)
    frame.set(_lens_frames())
    gaze.set(torch.zeros(N, 2))
    graph.reset()
    return frame, gaze, node


def _image(node: RetinaSamplerNode) -> torch.Tensor:
    image = node.img_foveated_raw
    assert isinstance(image, torch.Tensor)
    return image


def test_the_node_samples_each_envs_frame_at_its_gaze() -> None:
    """The policy observes the retina training traces, read out of the pixels a robot sends."""
    _, gaze, node = _sampler()
    retina = RetinaSampler(
        camera_model=LENS,
        cmf_a_deg=5.0,
        foveated_res=RES,
        pool_enabled=True,
        pool_res_mult=2,
        device="cpu",
    )
    frames = _lens_frames()
    gazes = torch.tensor([[10.0, -20.0], [-15.0, 30.0]])
    gaze.set(gazes)

    image = _image(node)
    assert (tuple(image.shape), image.dtype) == ((N, RES, RES, 3), torch.uint8)
    assert torch.equal(image, retina(frames, gazes))
    assert not torch.equal(image, retina(frames, torch.zeros(N, 2))), "sampled off the gaze"


def test_a_gaze_that_moves_before_the_next_frame_samples_the_frame_held_again() -> None:
    """The policy observes its gaze every tick and a frame only when one arrives: the image it
    reads is always the one at the gaze it reads beside it."""
    frame, gaze, node = _sampler()
    first = _image(node).clone()
    gaze.set(torch.tensor([[-15.0, 30.0], [5.0, 5.0]]))
    moved = _image(node).clone()
    assert not torch.equal(moved, first)

    frame.set(_lens_frames().flip(1))
    assert not torch.equal(_image(node), moved), "a new frame is sampled again"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"cmf_a_deg": 0.0}, "cmf_a_deg must be positive"),
        ({"foveated_res": 0}, "foveated_res must be positive"),
        ({"pool_res_mult": 0}, "pool_res_mult must be an int of at least 1"),
        ({"pool_res_mult": 1}, "pool_res_mult must be greater than 1 when pooling"),
    ],
)
def test_the_cfg_refuses_invalid_values(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _cfg(**overrides)
