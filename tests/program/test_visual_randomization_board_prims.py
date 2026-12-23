"""Visual randomization consumes the wired fixture's board prims.

Board recoloring requires a fixture dependency; disabling it refuses an unused
fixture. Reset resolves every shader under exactly one board prim per env and
refuses missing paths or wrong board prim counts. Tests use a real in-memory USD stage without Kit.
"""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import isaaclab.sim as sim_utils
import pytest
import torch
from dex_tensors.engine import Ref, Tick, build, external
from pxr import Usd, UsdGeom, UsdShade

from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.envs.rizon_sharpa.common import RS_LEFT_CAMERA, RS_RIGHT_ON_LEFT_CAMERA
from dextrah.nodes.camera_rig import NoCameraMaskCfg, resolve_camera_rig
from dextrah.nodes.fixture import FixtureSourceNode
from dextrah.nodes.scene.camera import CameraSourceNode
from dextrah.nodes.scene.visual_randomization import (
    VisualRandomizationNode,
    VisualRandomizationNodeCfg,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.tasks.vision import Vision
from tests.program.conftest import CASES, TaskCase, fake_env_for
from tests.program.test_fixture_nodes import fixture_cfg

N = 4
INFO = Info(N, "cpu")
BOARD_PRIM_PATHS = tuple(f"/World/envs/env_{i}/board/board" for i in range(N))


def _env() -> SimpleNamespace:
    """The RTX-rendered env the randomizer reads: its size and renderer kind."""
    return SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        cfg=SimpleNamespace(
            renderer_cfg=SimpleNamespace(renderer_type="isaac_rtx"), num_rerenders_on_reset=0
        ),
        profile=SimpleNamespace(cfg=RIZON_SHARPA_CELL.profile_cfg),
    )


def _camera() -> CameraSourceNode:
    cfg = resolve_camera_rig(
        RIZON_SHARPA_CELL.profile_cfg.name,
        {"left": RS_LEFT_CAMERA},
        fabric_camera_mounts=(),
        renderer_cfg=None,
    ).source_cfgs["left"]
    return cfg.make(_env(), parent=None, refresh_on=Tick().tick)


def test_depth_first_rig_supplies_an_rgb_camera_to_visual_randomization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A depth source preceding RGB must not own RGB texture randomization."""
    original = VisualRandomizationNode.__init__

    def require_rgb(
        self: VisualRandomizationNode,
        cfg: VisualRandomizationNodeCfg,
        env: SimpleNamespace,
        *,
        adr_increments: Ref,
        camera: CameraSourceNode,
        fixture: FixtureSourceNode | None = None,
    ) -> None:
        assert "rgb" in camera.cfg.data_types
        original(self, cfg, env, adr_increments=adr_increments, camera=camera, fixture=fixture)

    monkeypatch.setattr(VisualRandomizationNode, "__init__", require_rgb)
    with build("depth_then_rgb", info=INFO):
        vision = Vision(
            _env(),
            tick=Tick(),
            rig=resolve_camera_rig(
                RIZON_SHARPA_CELL.profile_cfg.name,
                {
                    "left": RS_LEFT_CAMERA.replace(data_types=("depth",), mask=NoCameraMaskCfg()),
                    # independent: a declared pair requires RGB on both streams
                    "right": RS_RIGHT_ON_LEFT_CAMERA.replace(pair_with=None),
                },
                fabric_camera_mounts=(),
                renderer_cfg=None,
            ),
            articulation=None,
            allow_partial_newton=True,
            texture_curriculum_full_from_start=False,
            num_adr_increments=0,
            adr_increments=external("adr", shape=()),
            robot_shader_subpaths=(),
            table_shader_subpath=RIZON_SHARPA_CELL.world.table_shader_subpath,
            board=None,
            randomize_board_materials=False,
        )
    assert tuple(vision.images) == ("depth_left", "img_right")
    assert tuple(vision.raw_images) == ("img_right_raw",)


def _randomizer_cfg(**overrides: bool | str) -> VisualRandomizationNodeCfg:
    """Every other randomization off, so the board is the only shader pass."""
    values: dict[str, bool | str | int] = dict(
        num_adr_increments=50,
        randomize_dome_light=False,
        dome_light_per_env=False,
        dome_light_texture_width_px=None,
        randomize_sphere_light=False,
        randomize_object_materials=False,
        randomize_table_materials=False,
        randomize_robot_materials=False,
        texture_curriculum_full_from_start=True,
        table_shader_subpath=RIZON_SHARPA_CELL.world.table_shader_subpath,
    )
    values.update(overrides)
    return VisualRandomizationNodeCfg(**values)


@pytest.fixture
def kit_stage() -> Iterator[Usd.Stage]:
    """Isaac Lab's current stage, an in-memory one."""
    stage = Usd.Stage.CreateInMemory()
    with sim_utils.use_stage(stage):
        yield stage


def _author_scene(stage: Usd.Stage) -> tuple[dict[str, list[str]], list[str]]:
    """Per env the fixture's board prim with two shaders under its Looks scope (the FMB
    board is a multi-shader asset), plus a table and an object shader the board pass must
    leave alone. Returns the board shaders by board prim and the decoys."""
    board_shaders: dict[str, list[str]] = {}
    decoys: list[str] = []
    for i, path in enumerate(BOARD_PRIM_PATHS):
        UsdGeom.Xform.Define(stage, path)
        board_shaders[path] = [f"{path}/Looks/{name}/Shader" for name in ("mat_a", "mat_b")]
        for shader in board_shaders[path]:
            UsdShade.Shader.Define(stage, shader)
        for decoy in (
            f"/World/envs/env_{i}/table/Looks/OmniPBR/Shader",
            f"/World/envs/env_{i}/object/Looks/Shader",
        ):
            UsdShade.Shader.Define(stage, decoy)
            decoys.append(decoy)
    return board_shaders, decoys


def test_board_randomization_without_a_fixture_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="randomize_board_materials=True needs the fixture"):
        with build("boardless", info=INFO):
            _randomizer_cfg(randomize_board_materials=True).make(
                _env(), adr_increments=external("adr_increments", shape=()), camera=_camera()
            )


def test_a_fixture_wired_without_board_randomization_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="randomize_board_materials=False but a fixture"):
        with build("unread", info=INFO):
            tick = Tick()
            fixture = fixture_cfg().make(_env(), refresh_on=tick.tick)
            _randomizer_cfg(randomize_board_materials=False).make(
                _env(),
                adr_increments=external("adr_increments", shape=()),
                fixture=fixture,
                camera=_camera(),
            )


def _board_node(tmp_path: Path) -> tuple[VisualRandomizationNode, FixtureSourceNode, Path]:
    """The randomizer wired to a fixture with the board pass on; the table texture pool
    the board draws from holds one texture, and every texture directory is configured, so
    no asset tree is read. The fixture's paths are set by each test, as ``setup_scene``
    would author them (Isaac Lab)."""
    texture = tmp_path / "wood.png"
    texture.write_bytes(b"")
    with build("board", info=INFO):
        tick = Tick()
        fixture = fixture_cfg().make(_env(), refresh_on=tick.tick)
        node = _randomizer_cfg(
            randomize_board_materials=True,
            dome_light_textures_dir=str(tmp_path),
            object_textures_dir=str(tmp_path),
            table_textures_dir=str(tmp_path),
        ).make(
            _env(),
            adr_increments=external("adr_increments", shape=()),
            fixture=fixture,
            camera=_camera(),
        )
    assert isinstance(node, VisualRandomizationNode)
    return node, fixture, texture


def test_a_fixture_count_other_than_one_per_env_is_refused_at_first_reset(
    kit_stage: Usd.Stage, tmp_path: Path
) -> None:
    """The fixture authors one board per env of the scene it set up; the randomizer indexes
    the resolved shaders by env_id under the build's ``info.num_envs``. A count that is not
    one per env is refused before any prim lookup, not on an env_id deep in reset — here
    every published path exists on the stage and only the count is off. (A fixture whose
    ``setup_scene`` never ran has no paths at all and fails on the property itself.)"""
    node, fixture, _ = _board_node(tmp_path)
    _author_scene(kit_stage)
    fixture._board_prim_paths = BOARD_PRIM_PATHS[:2]
    with pytest.raises(ValueError, match="fixture published 2 board prim paths for 4 envs"):
        node.reset()


def test_a_published_path_the_stage_does_not_define_is_refused_at_first_reset(
    kit_stage: Usd.Stage, tmp_path: Path
) -> None:
    """The paths are the fixture's word and the stage is the truth: a published board prim
    the stage does not define stops the run instead of leaving that env's board plain."""
    node, fixture, _ = _board_node(tmp_path)
    _author_scene(kit_stage)
    fixture._board_prim_paths = BOARD_PRIM_PATHS[:3] + ("/World/envs/env_3/board/elsewhere",)
    with pytest.raises(ValueError, match="Board prim not found: /World/envs/env_3/board/elsewhere"):
        node.reset()


def test_randomizes_exactly_the_fixtures_board_shaders(
    kit_stage: Usd.Stage, tmp_path: Path
) -> None:
    node, fixture, texture = _board_node(tmp_path)
    fixture._board_prim_paths = BOARD_PRIM_PATHS
    board_shaders, decoys = _author_scene(kit_stage)

    node.reset()  # first-reset resolution only
    resolved = [
        sorted(prim.GetPath().pathString for prim in group) for group in node._board_mat_prims
    ]
    assert resolved == [sorted(board_shaders[path]) for path in BOARD_PRIM_PATHS]
    assert node._object_mat_prims == [] and node._table_shader_prims == []

    node.reset(torch.tensor([0, 2]))
    for env_id, path in enumerate(BOARD_PRIM_PATHS):
        for shader in board_shaders[path]:
            prim = kit_stage.GetPrimAtPath(shader)
            diffuse = prim.GetAttribute("inputs:diffuse_texture")
            roughness = prim.GetAttribute("inputs:reflection_roughness_constant")
            if env_id in (0, 2):
                assert diffuse.Get().path == str(texture)
                assert 0.0 <= roughness.Get() <= 1.0
            else:
                assert not diffuse.HasAuthoredValue() and not roughness.HasAuthoredValue()
    for decoy in decoys:
        assert not kit_stage.GetPrimAtPath(decoy).GetAttribute("inputs:diffuse_texture").IsValid()


# the registered tasks with an RGB camera: the ones that build the randomizer
RANDOMIZED_CASES = [
    case
    for case in CASES
    if any("rgb" in camera.data_types for camera in case.cfg_factory().cameras.values())
]


def test_the_registered_board_students_are_cases() -> None:
    """The cases below reach the boarded students, so the wiring check cannot pass vacuously."""
    assert {
        "Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program",
        "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program",
    } <= {case.id for case in RANDOMIZED_CASES}


@pytest.mark.parametrize("case", RANDOMIZED_CASES, ids=[case.id for case in RANDOMIZED_CASES])
def test_a_registered_task_recolours_its_board(case: TaskCase) -> None:
    """Registered tasks with a randomized board wire it as the fixture dependency.

    Tasks without a board supply no fixture."""
    cfg = case.cfg_factory()
    nodes = cfg.build_program(fake_env_for(cfg)).graph.nodes
    randomizer, board = nodes["visual_randomization"], nodes.get("board")
    assert randomizer.cfg.randomize_board_materials is (board is not None)
    assert randomizer._fixture is board


@pytest.mark.parametrize("case", RANDOMIZED_CASES, ids=[case.id for case in RANDOMIZED_CASES])
def test_board_randomization_can_be_explicitly_disabled(case: TaskCase) -> None:
    cfg = case.cfg_factory()
    cfg.visual_dr.randomize_board_materials = False
    nodes = cfg.build_program(fake_env_for(cfg)).graph.nodes
    assert nodes["visual_randomization"].cfg.randomize_board_materials is False


def test_boardless_task_refuses_explicit_board_randomization() -> None:
    case = next(
        case
        for case in RANDOMIZED_CASES
        if case.id == "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
    )
    cfg = case.cfg_factory()
    cfg.visual_dr.randomize_board_materials = True
    with pytest.raises(ValueError, match="randomize_board_materials=True needs the fixture"):
        cfg.build_program(fake_env_for(cfg))


def test_newton_visual_dr_requires_explicit_acceptance_of_reduced_distribution() -> None:
    cfg = _randomizer_cfg(randomize_board_materials=True, allow_partial_newton=False)
    with pytest.raises(ValueError, match="env.visual_dr.allow_partial_newton=True"):
        cfg.validate_renderer("newton_warp", node_name="visual_randomization")
    cfg.allow_partial_newton = True
    with pytest.warns(
        RuntimeWarning, match="board materials.*Continuing with the reduced distribution"
    ):
        cfg.validate_renderer("newton_warp", node_name="visual_randomization")


@pytest.mark.parametrize("renderer", ["isaac_rtx", "ovrtx"])
def test_other_renderers_do_not_require_partial_newton_acceptance(renderer: str) -> None:
    cfg = _randomizer_cfg(randomize_board_materials=True, allow_partial_newton=False)
    cfg.validate_renderer(renderer, node_name="visual_randomization")


@pytest.mark.parametrize("allow_partial", [False, True])
def test_vision_build_enforces_the_newton_capability_gate(allow_partial: bool) -> None:
    expected = (
        pytest.warns(RuntimeWarning, match="Continuing with the reduced distribution")
        if allow_partial
        else pytest.raises(ValueError, match="env.visual_dr.allow_partial_newton=True")
    )
    with expected, build("newton_vision", info=INFO):
        Vision(
            _env(),
            tick=Tick(),
            rig=resolve_camera_rig(
                RIZON_SHARPA_CELL.profile_cfg.name,
                {"left": RS_LEFT_CAMERA},
                fabric_camera_mounts=(),
                renderer_cfg=DextrahRendererCfg().newton_warp,
            ),
            articulation=None,
            allow_partial_newton=allow_partial,
            texture_curriculum_full_from_start=False,
            num_adr_increments=0,
            adr_increments=external("adr", shape=()),
            robot_shader_subpaths=(),
            table_shader_subpath=RIZON_SHARPA_CELL.world.table_shader_subpath,
            board=None,
            randomize_board_materials=False,
        )
