"""The scene nodes that show environment maps under Newton's renderer.

Newton's renderers read no USD light. The visual randomizer hands the camera's renderer the
dome-light HDR textures once and, at each reset, the draw of each dome light it re-drew: an
env's own, or the one every env shares. CPU: a renderer without a scene stands in for the
camera's, small synthetic EXRs for the pinned HDRs, and a real in-memory USD stage is Isaac
Lab's.
"""

import random
import weakref
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import isaaclab.sim as sim_utils
import numpy as np
import pytest
import torch
from dex_tensors.engine import Tick, build, external
from pxr import Usd

from dextrah.envs.rizon_sharpa.common import RS_LEFT_CAMERA
from dextrah.nodes.camera_rig import resolve_camera_rig
from dextrah.nodes.scene.visual_randomization import (
    VisualRandomizationNode,
    VisualRandomizationNodeCfg,
)
from dextrah.nodes.scene.world import dome_light_paths
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.test_visual_randomization_ovrtx import (
    INFO,
    TABLE_SHADER,
    FakeDextrahOVRTXRenderer,
    N,
    _author_scene,
    _env,
)
from tests.test_dome_light_textures import write_exr

wp = pytest.importorskip("warp")

from dextrah.newton.environment_maps import (  # noqa: E402
    DOME_INTENSITY_AT_UNIT_GAIN,
    EnvironmentMaps,
)
from dextrah.newton.renderer import DextrahNewtonWarpRenderer  # noqa: E402

# Three HDR textures of one linear radiance each; the first is past full scale in its red.
RADIANCES = ((4.0, 1.0, 0.02), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
INTENSITY_RANGE = (1000.0, 4000.0)


class _NewtonRenderer(DextrahNewtonWarpRenderer):
    """Dextrah's Newton renderer without a scene: the device its maps live on, and no
    camera's render data."""

    def __init__(self) -> None:
        self.backend = SimpleNamespace(device="cpu")
        self._render_datas = weakref.WeakSet()
        self.shown: list[tuple[EnvironmentMaps, str]] = []

    def show_environment_maps(self, maps: EnvironmentMaps, *, shown_for: str) -> None:
        super().show_environment_maps(maps, shown_for=shown_for)
        self.shown.append((maps, shown_for))


@pytest.fixture
def stage() -> Iterator[Usd.Stage]:
    stage = Usd.Stage.CreateInMemory()
    with sim_utils.use_stage(stage):
        yield stage


@pytest.fixture
def assigned(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, np.ndarray]]:
    """Every assignment the randomizer hands the environment maps, as it is carried out."""
    calls: list[dict[str, np.ndarray]] = []
    assign = EnvironmentMaps.assign

    def record(
        maps: EnvironmentMaps,
        worlds: np.ndarray,
        textures: np.ndarray,
        rotations_xyzw: np.ndarray,
        gains: np.ndarray,
    ) -> None:
        calls.append(
            dict(worlds=worlds, textures=textures, rotations_xyzw=rotations_xyzw, gains=gains)
        )
        assign(maps, worlds, textures, rotations_xyzw, gains)

    monkeypatch.setattr(EnvironmentMaps, "assign", record)
    return calls


def _dome_textures(tmp_path: Path, radiances: tuple[tuple[float, float, float], ...]) -> str:
    """A directory of one 8 x 4 EXR per radiance, in the order the randomizer scans them."""
    directory = tmp_path / "dome"
    directory.mkdir(parents=True)
    for index, (red, green, blue) in enumerate(radiances):
        # OpenCV stores blue first.
        write_exr(directory / f"{index}.exr", np.full((4, 8, 3), (blue, green, red), np.float32))
    return str(directory)


def _randomizer(
    env: SimpleNamespace,
    tmp_path: Path,
    renderer_type: str,
    *,
    dome_light_per_env: bool,
    radiances: tuple[tuple[float, float, float], ...] = RADIANCES,
    dome_light_probability: float = 1.0,
    dome_light_intensity_range: tuple[float, float] = INTENSITY_RANGE,
    dome_light_texture_width_px: int | None = None,
) -> VisualRandomizationNode:
    """The dome-light pass alone."""
    camera_cfg = resolve_camera_rig(
        RIZON_SHARPA_CELL.profile_cfg.name,
        {"left": RS_LEFT_CAMERA},
        fabric_camera_mounts=(),
        renderer_cfg=None,
    ).source_cfgs["left"]
    with build("dome", info=INFO):
        camera = camera_cfg.make(env, parent=None, refresh_on=Tick().tick)
        node = VisualRandomizationNodeCfg(
            num_adr_increments=50,
            renderer_type=renderer_type,
            dome_light_per_env=dome_light_per_env,
            dome_light_texture_width_px=dome_light_texture_width_px,
            randomize_object_materials=False,
            randomize_table_materials=False,
            randomize_robot_materials=False,
            table_shader_subpath=TABLE_SHADER,
            dome_light_probability=dome_light_probability,
            dome_light_intensity_range=dome_light_intensity_range,
            texture_curriculum_full_from_start=True,
            dome_light_textures_dir=_dome_textures(tmp_path, radiances),
            # The passes that draw these are off; a stated directory keeps the scan local.
            object_textures_dir=str(tmp_path),
            table_textures_dir=str(tmp_path),
        ).make(env, adr_increments=external("adr_increments", shape=()), camera=camera)
    return node


def _seen(maps: EnvironmentMaps) -> list[list[int]]:
    """Each world's red, green and blue where a camera's ray misses its scene."""
    rays = np.zeros((1, 1, 1, 2, 3), dtype=np.float32)
    rays[0, 0, 0, 1] = (-1.0, 0.0, 0.0)
    color = wp.zeros((N, 1, 1), dtype=wp.uint32, device="cpu")
    maps.fill(
        color,
        wp.array([wp.transform_identity()] * N, dtype=wp.transformf, device="cpu"),
        wp.array(rays, dtype=wp.vec3f, device="cpu"),
    )
    return [[(pixel >> shift) & 0xFF for shift in (0, 8, 16)] for pixel in color.numpy()[:, 0, 0]]


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def test_each_envs_dome_light_is_redrawn_behind_its_world_at_its_reset(
    stage: Usd.Stage, tmp_path: Path, assigned: list[dict[str, np.ndarray]]
) -> None:
    _author_scene(stage, True)
    renderer = _NewtonRenderer()
    asked: list[object] = []
    node = _randomizer(_env(renderer, asked), tmp_path, "newton_warp", dome_light_per_env=True)

    node.reset()  # first-reset setup: the maps are handed over, every dome light drawn

    assert len(asked) == 1
    [(maps, shown_for)] = renderer.shown
    assert shown_for == "VisualRandomizationNode"
    [setup] = assigned
    assert setup["worlds"].tolist() == [0, 1, 2]

    node.reset(torch.tensor([2, 0]))

    # The renderer keeps the maps it was handed; a reset re-assigns its own envs alone.
    assert renderer.shown == [(maps, shown_for)]
    _, partial = assigned
    assert partial["worlds"].tolist() == [2, 0]
    for draw in assigned:
        assert set(draw["textures"].tolist()) <= {0, 1, 2}
        np.testing.assert_allclose(np.linalg.norm(draw["rotations_xyzw"], axis=1), 1.0)
        intensities = draw["gains"] * DOME_INTENSITY_AT_UNIT_GAIN
        assert (intensities >= INTENSITY_RANGE[0]).all()
        assert (intensities <= INTENSITY_RANGE[1]).all()
    # Each env's draw is its own.
    assert len({tuple(rotation) for rotation in partial["rotations_xyzw"]}) == 2
    # Newton reads no USD light, so none is written.
    for path in dome_light_paths(True, N):
        assert not stage.GetPrimAtPath(path).GetAttribute("inputs:texture:file").HasAuthoredValue()


def test_the_shared_dome_light_is_redrawn_behind_every_world_at_any_envs_reset(
    stage: Usd.Stage, tmp_path: Path, assigned: list[dict[str, np.ndarray]]
) -> None:
    node = _randomizer(
        _env(_NewtonRenderer(), []), tmp_path, "newton_warp", dome_light_per_env=False
    )

    node.reset()
    node.reset(torch.tensor([1]))

    assert len(assigned) == 2
    for draw in assigned:
        assert draw["worlds"].tolist() == [0, 1, 2]
        # One draw, behind every world.
        assert len(set(draw["textures"].tolist())) == 1
        assert len({tuple(rotation) for rotation in draw["rotations_xyzw"]}) == 1
        assert len(set(draw["gains"].tolist())) == 1


def test_a_dome_light_keeps_its_draw_while_its_probability_passes_it_over(
    stage: Usd.Stage, tmp_path: Path, assigned: list[dict[str, np.ndarray]]
) -> None:
    node = _randomizer(
        _env(_NewtonRenderer(), []),
        tmp_path,
        "newton_warp",
        dome_light_per_env=True,
        dome_light_probability=0.0,
    )

    node.reset()
    node.reset(torch.arange(N))

    # Every dome light is drawn once, at setup, as an RTX renderer's shows a texture then.
    [setup] = assigned
    assert setup["worlds"].tolist() == [0, 1, 2]


def test_newton_shows_the_draw_an_rtx_renderers_dome_light_is_given(
    stage: Usd.Stage, tmp_path: Path, assigned: list[dict[str, np.ndarray]]
) -> None:
    _author_scene(stage, True)
    newton = _randomizer(
        _env(_NewtonRenderer(), []), tmp_path / "newton", "newton_warp", dome_light_per_env=True
    )
    rtx = _randomizer(
        _env(FakeDextrahOVRTXRenderer(), []), tmp_path / "rtx", "isaac_rtx", dome_light_per_env=True
    )
    for node in (newton, rtx):
        node.reset()
        _seed(7)
        node.reset(torch.arange(N))

    drawn = assigned[-1]
    for env_id, path in enumerate(dome_light_paths(True, N)):
        dome = stage.GetPrimAtPath(path)
        texture = Path(dome.GetAttribute("inputs:texture:file").Get().path)
        assert texture.name == f"{drawn['textures'][env_id]}.exr"
        orient = dome.GetAttribute("xformOp:orient").Get()
        np.testing.assert_allclose(
            drawn["rotations_xyzw"][env_id], (*orient.GetImaginary(), orient.GetReal())
        )
        intensity = dome.GetAttribute("inputs:intensity").Get()
        assert drawn["gains"][env_id] * DOME_INTENSITY_AT_UNIT_GAIN == pytest.approx(intensity)


def test_a_dome_lights_intensity_is_its_maps_brightness(stage: Usd.Stage, tmp_path: Path) -> None:
    renderer = _NewtonRenderer()
    dim = 0.2 * DOME_INTENSITY_AT_UNIT_GAIN
    node = _randomizer(
        _env(renderer, []),
        tmp_path,
        "newton_warp",
        dome_light_per_env=True,
        radiances=RADIANCES[:1],
        dome_light_intensity_range=(dim, dim),
    )

    node.reset()

    # 0.2 of the radiance (4, 1, 0.02), display-encoded: its red, past full scale as
    # stored, is brought within it.
    [(maps, _)] = renderer.shown
    assert _seen(maps) == [[230, 123, 21]] * N


def test_newton_draws_the_dome_light_textures_at_the_stated_width(
    stage: Usd.Stage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    node = _randomizer(
        _env(_NewtonRenderer(), []),
        tmp_path,
        "newton_warp",
        dome_light_per_env=True,
        dome_light_texture_width_px=4,
    )

    node.reset()

    cache = tmp_path / "cache" / "dextrah" / "dome_light_textures"
    assert len(list(cache.glob("*.exr"))) == len(RADIANCES)


def test_a_newton_renderer_that_shows_no_maps_is_refused(stage: Usd.Stage, tmp_path: Path) -> None:
    node = _randomizer(_env(object(), []), tmp_path, "newton_warp", dome_light_per_env=True)

    with pytest.raises(
        TypeError, match=r"camera 'left' renders with object\. Select renderer=newton_warp"
    ):
        node.reset()
