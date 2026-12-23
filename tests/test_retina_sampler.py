"""The retina sampler: the foveated image read out of a lens's whole image where the sim's
foveated camera traces its rays."""

import math

import numpy as np
import pytest
import torch

from dextrah.envs.rizon_sharpa.clutter_lift.program_env_cfg import (
    DextrahRizonSharpaFoveatedClutterLiftProgramEnvCfg,
)
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.sensors.camera_params import fixed_camera_params
from dextrah.sensors.foveated import (
    RETINA_FIELD_GEOMETRY,
    RETINA_FOV_TYPE,
    RETINA_RADIUS_NORM,
    RETINA_STYLE,
    RETINAL_WINDOW_SIDE,
    FisheyeCalibration,
    fovi_camera_calibration,
    renderer_lens,
)
from dextrah.sensors.retina_sampler import RetinaSampler, gaze_rotations

pytest.importorskip("fovi")
from fovi.sensing.coords import SamplingCoords, auto_match_num_coords  # noqa: E402
from fovi.sensing.projection import CameraModel, angular_directions  # noqa: E402

# An ideal equidistant fisheye seeing 80 deg off its axis: 2 deg per pixel on a 60 x 96 image.
HEIGHT, WIDTH = 60, 96
CAMERA: FisheyeCalibration = {
    "model": "fisheye",
    "image_size": (HEIGHT, WIDTH),
    "intrinsics": (90.0 / math.pi, 90.0 / math.pi, (WIDTH - 1) / 2, (HEIGHT - 1) / 2),
    "distortion": (0.0, 0.0, 0.0, 0.0),
    "max_angle_deg": 80.0,
}
CMF_A_DEG = 5.0
RES = 16
CENTRE = RES // 2


def _sampler(pool_enabled: bool = False, pool_res_mult: int = 2, res: int = RES) -> RetinaSampler:
    return RetinaSampler(
        camera_model=CAMERA,
        cmf_a_deg=CMF_A_DEG,
        foveated_res=res,
        pool_enabled=pool_enabled,
        pool_res_mult=pool_res_mult,
        device="cpu",
    )


def _pixel_image() -> torch.Tensor:
    """An image whose pixel (row, column) holds (column + 1, row + 1, 200), shape (1, H, W, 3)."""
    rows = torch.arange(1, HEIGHT + 1, dtype=torch.uint8)[:, None].expand(HEIGHT, WIDTH)
    columns = torch.arange(1, WIDTH + 1, dtype=torch.uint8)[None, :].expand(HEIGHT, WIDTH)
    return torch.stack((columns, rows, torch.full_like(rows, 200)), dim=-1)[None]


def _sim_coords(camera: CameraModel, cmf_a_deg: float, res: int) -> SamplingCoords:
    """The retina as ``isaaclab_fovi``'s camera builds it (``build_retinal_coords``)."""
    fov = camera.field_of_view(RETINAL_WINDOW_SIDE, 1.0)
    matched, _ = auto_match_num_coords(
        fov,
        cmf_a_deg,
        res,
        RETINA_STYLE,
        1,
        "cpu",
        quiet=True,
        fov_type=RETINA_FOV_TYPE,
        radius_norm=RETINA_RADIUS_NORM,
        field_geometry=RETINA_FIELD_GEOMETRY,
    )
    return SamplingCoords(
        fov=fov,
        cmf_a=cmf_a_deg,
        res=matched,
        device="cpu",
        style=RETINA_STYLE,
        fov_type=RETINA_FOV_TYPE,
        radius_norm=RETINA_RADIUS_NORM,
        field_geometry=RETINA_FIELD_GEOMETRY,
    )


def _pan_then_tilt(tilt_deg: float, pan_deg: float) -> torch.Tensor:
    """A turn left by ``pan_deg`` about the camera's down axis, then up by ``tilt_deg``."""
    tilt, pan = math.radians(tilt_deg), math.radians(pan_deg)
    about_down = torch.tensor(
        [[math.cos(pan), 0.0, -math.sin(pan)], [0.0, 1.0, 0.0], [math.sin(pan), 0.0, math.cos(pan)]]
    )
    about_right = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(tilt), -math.sin(tilt)],
            [0.0, math.sin(tilt), math.cos(tilt)],
        ]
    )
    return about_down @ about_right


@pytest.mark.parametrize("gaze", [(0.0, 0.0), (20.0, 0.0), (0.0, -30.0), (-25.0, 40.0)])
def test_each_sample_reads_the_pixel_its_turned_ray_lands_on(gaze: tuple[float, float]) -> None:
    image = _pixel_image()
    foveated = _sampler()(image, torch.tensor([gaze]))

    camera = CameraModel.from_config(CAMERA)
    coords = _sim_coords(camera, CMF_A_DEG, RES)
    rays = angular_directions(coords.cartesian, coords.fov).float()
    pixels, seen = camera.project(rays @ _pan_then_tilt(*gaze).T)
    column = torch.floor(pixels[:, 0] + 0.5).long().clamp(0, WIDTH - 1)
    row = torch.floor(pixels[:, 1] + 0.5).long().clamp(0, HEIGHT - 1)
    # The sim publishes a sample inside the retina's round field that the lens sees.
    kept = seen & coords.valid_mask
    expected = image[0, row, column] * kept[:, None]
    expected = coords.as_grid(expected.T[None]).permute(0, 2, 3, 1)

    assert foveated.dtype == torch.uint8
    assert foveated.shape == (1, RES, RES, 3)
    assert torch.equal(foveated, expected)
    # The case means something only if the lens sees part of the retina.
    assert kept.any()


def test_gaze_rotation_is_the_pan_then_tilt_turn() -> None:
    rotation = gaze_rotations(torch.tensor([[-25.0, 40.0]]))[0]
    assert torch.allclose(rotation, _pan_then_tilt(-25.0, 40.0), atol=1e-6)


def test_foveated_image_is_upright_and_the_gaze_looks_up_and_left() -> None:
    sampler = _sampler()
    image = _pixel_image()

    def read(tilt_deg: float, pan_deg: float) -> torch.Tensor:
        return sampler(image, torch.tensor([[tilt_deg, pan_deg]]))[0].long()

    ahead = read(0.0, 0.0)
    # (column + 1, row + 1) of the pixels read just right of and just below the centre
    right, below = ahead[CENTRE, CENTRE + 2], ahead[CENTRE + 2, CENTRE]
    assert right[0] > ahead[CENTRE, CENTRE - 2][0]
    assert below[1] > ahead[CENTRE - 2, CENTRE][1]
    # an upward gaze reads rows above, a leftward gaze columns to the left
    assert read(20.0, 0.0)[CENTRE, CENTRE][1] < ahead[CENTRE, CENTRE][1]
    assert read(0.0, 20.0)[CENTRE, CENTRE][0] < ahead[CENTRE, CENTRE][0]


def test_samples_the_lens_cannot_see_are_zero() -> None:
    foveated = _sampler()(_pixel_image(), torch.tensor([[0.0, 75.0]]))
    blue = foveated[0, :, :, 2]
    assert (blue == 0).any()
    assert (blue == 200).any()


@pytest.mark.parametrize("gaze", [(0.0, 0.0), (-25.0, 40.0)])
def test_a_pooled_sample_is_the_mean_of_its_block_of_the_denser_retina(
    gaze: tuple[float, float],
) -> None:
    image, angles = _pixel_image(), torch.tensor([gaze])
    foveated = _sampler(pool_enabled=True, pool_res_mult=2)(image, angles)

    # The retina of twice the side, one pixel per sample, averaged 2 x 2.
    dense = _sampler(res=2 * RES)(image, angles).permute(0, 3, 1, 2).float()
    block_mean = torch.nn.functional.avg_pool2d(dense, 2).permute(0, 2, 3, 1)
    # The blocks the lens sees whole: the image's blue is 200 wherever it is seen.
    whole = block_mean[..., 2] == 200.0

    assert foveated.dtype == torch.uint8
    assert foveated.shape == (1, RES, RES, 3)
    assert whole.sum() > RES * RES // 4
    difference = (foveated.float() - block_mean)[whole].abs()
    # A mean of bytes rounds to the nearest one.
    assert difference.max() <= 0.5
    # The means differ from any one pixel's value, so a block was pooled, not subsampled.
    assert (difference > 0).any()


def test_a_flat_image_pools_to_itself() -> None:
    flat = torch.full((1, HEIGHT, WIDTH, 3), 77, dtype=torch.uint8)
    foveated = _sampler(pool_enabled=True, pool_res_mult=3)(flat, torch.zeros(1, 2))
    assert foveated[0, CENTRE - 2 : CENTRE + 2, CENTRE - 2 : CENTRE + 2].eq(77).all()


def test_a_pooled_sample_at_the_lens_edge_averages_only_what_the_lens_sees() -> None:
    flat = torch.full((1, HEIGHT, WIDTH, 3), 77, dtype=torch.uint8)
    foveated = _sampler(pool_enabled=True, pool_res_mult=2)(flat, torch.tensor([[0.0, 75.0]]))
    # The gaze puts the lens's edge inside the retina: some samples see it and some do not.
    assert (foveated == 0).any()
    assert (foveated == 77).any()
    # A block the edge crosses reads the flat value too, undimmed by the part the lens misses.
    assert ((foveated == 0) | (foveated == 77)).all()


def test_an_unpooled_retina_reads_one_pixel_per_sample_whatever_its_pool_res_mult() -> None:
    image, angles = _pixel_image(), torch.tensor([[-25.0, 40.0]])
    unpooled = _sampler(pool_enabled=False, pool_res_mult=3)(image, angles)
    assert torch.equal(unpooled, _sampler(pool_enabled=False, pool_res_mult=1)(image, angles))
    assert not torch.equal(unpooled, _sampler(pool_enabled=True, pool_res_mult=3)(image, angles))


@pytest.mark.parametrize("pool_res_mult", [0, -1, 2.0, True])
def test_a_pool_res_mult_that_is_not_a_whole_count_is_refused(pool_res_mult: object) -> None:
    with pytest.raises(ValueError, match="pool_res_mult must be an int of at least 1"):
        _sampler(pool_enabled=True, pool_res_mult=pool_res_mult)


def test_frames_of_another_size_than_the_calibrated_one_are_refused() -> None:
    half = _pixel_image()[:, :, : WIDTH // 2]
    with pytest.raises(ValueError, match=r"calibrated \(60, 96\) image, got frames of \(60, 48\)"):
        _sampler()(half, torch.zeros(1, 2))


def test_the_task_retina_is_the_sim_cameras_on_the_cell_fisheye() -> None:
    camera = DextrahRizonSharpaFoveatedClutterLiftProgramEnvCfg().foveated_camera
    camera_model = fovi_camera_calibration(
        fixed_camera_params(RIZON_SHARPA_CELL.cameras[camera.camera])
    )
    sampler = RetinaSampler(
        camera_model=camera_model,
        cmf_a_deg=camera.cmf_a_deg,
        foveated_res=camera.foveated_res,
        pool_enabled=camera.pool_enabled_deploy,
        pool_res_mult=camera.pool_res_mult,
        device="cpu",
    )
    coords = _sim_coords(
        CameraModel.from_config(camera_model), camera.cmf_a_deg, camera.foveated_res
    )
    assert sampler.image_size == (1200, 1920)
    assert sampler.coords.cartesian.shape == coords.cartesian.shape
    assert torch.allclose(sampler.coords.cartesian, coords.cartesian, atol=1e-6)
    assert torch.equal(sampler.coords.valid_mask, coords.valid_mask)


def test_renderer_lens_is_the_cell_cameras_k_and_lens() -> None:
    camera = fixed_camera_params(RIZON_SHARPA_CELL.cameras["basler_center"])

    matrix, lens = renderer_lens(fovi_camera_calibration(camera))

    np.testing.assert_allclose(matrix, np.asarray(camera.intrinsic_matrix))
    assert lens == camera.lens


@pytest.mark.gpu
@pytest.mark.parametrize("pool_enabled", [False, True])
def test_the_sampler_replays_inside_a_cuda_graph(pool_enabled: bool) -> None:
    """The robot host captures its tick as a CUDA graph, so one sampler call must record and
    replay the foveated image of the frame and gaze in its buffers at replay."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    sampler = RetinaSampler(
        camera_model=CAMERA,
        cmf_a_deg=CMF_A_DEG,
        foveated_res=RES,
        pool_enabled=pool_enabled,
        pool_res_mult=2,
        device="cuda",
    )
    image = _pixel_image().cuda()
    gaze = torch.zeros(1, 2, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        sampler(image, gaze)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        foveated = sampler(image, gaze)

    image.copy_(image.flip(1))
    gaze.copy_(torch.tensor([[-25.0, 40.0]]))
    graph.replay()

    assert torch.equal(foveated, sampler(image, gaze))
