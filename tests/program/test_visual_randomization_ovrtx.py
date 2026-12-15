"""Under the OVRTX renderer the program visual randomizer publishes every write it makes.

OVRTX renders a detached copy of the scene: a USD ``Set`` alone never reaches the frame. The
program node therefore records each randomized attribute with the renderer's scene-update
adapter (``DextrahOVRTXRenderer.scene_updates``), and flushes once at
first-reset setup and once per reset. The renderer is the backend of the wired camera's
renderer cfg; any other backend under ``renderer_type="ovrtx"`` is refused at first reset. Under
another renderer no adapter is looked up. CPU and SDK-free: a stub stands in for the pinned
OVRTX renderer module and a real in-memory USD stage is Isaac Lab's current stage.
"""

import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import isaaclab.sim as sim_utils
import pytest
import torch
from dex_tensors.engine import Tick, build, external
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from dextrah.envs.rizon_sharpa.common import RS_LEFT_CAMERA
from dextrah.nodes.camera_rig import resolve_camera_rig
from dextrah.nodes.scene.camera import CameraSourceNode
from dextrah.nodes.scene.visual_randomization import (
    VisualRandomizationNode,
    VisualRandomizationNodeCfg,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from tests.program.test_fixture_nodes import fixture_cfg

N = 3
INFO = Info(N, "cpu")
ROBOT_SHADER = "Looks/arm/Shader"
# The table shader _author_scene defines. Each robot cell states its own table shader.
TABLE_SHADER = "table/Looks/OmniPBR/Shader"


class SceneUpdates:
    """The adapter's interface: every recorded value, and the records each flush published."""

    def __init__(self) -> None:
        self.pending: list[tuple[str, object]] = []
        self.flushes: list[list[tuple[str, object]]] = []

    def record(self, attribute: Usd.Attribute, value: object) -> None:
        self.pending.append((str(attribute.GetPath()), value))

    def flush(self) -> None:
        self.flushes.append(self.pending)
        self.pending = []


class FakeDextrahOVRTXRenderer:
    """Stands in for ``DextrahOVRTXRenderer``: the one member the randomizer reads."""

    def __init__(self) -> None:
        self.scene_updates = SceneUpdates()


@pytest.fixture
def renderer_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The pinned renderer module, without the OVRTX SDK."""
    module = ModuleType("dextrah.ovrtx.renderer")
    module.DextrahOVRTXRenderer = FakeDextrahOVRTXRenderer
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


@pytest.fixture
def stage() -> Iterator[Usd.Stage]:
    stage = Usd.Stage.CreateInMemory()
    with sim_utils.use_stage(stage):
        yield stage


def _env(renderer: object, asked: list[object]) -> SimpleNamespace:
    """The env the randomizer reads, whose simulation context hands out ``renderer`` for the
    renderer cfg it is asked for, appending each cfg asked to ``asked``."""

    def get_or_create_backend(renderer_cfg: object) -> object:
        asked.append(renderer_cfg)
        return renderer

    return SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        cfg=SimpleNamespace(
            renderer_cfg=SimpleNamespace(renderer_type="ovrtx"), num_rerenders_on_reset=0
        ),
        profile=SimpleNamespace(cfg=RIZON_SHARPA_CELL.profile_cfg),
        sim=SimpleNamespace(get_or_create_backend=get_or_create_backend),
        _object_prim_paths=[[f"/World/envs/env_{i}/object" for i in range(N)]],
    )


def _author_scene(stage: Usd.Stage) -> list[str]:
    """Every prim kind the randomizer writes: the dome light, the ground and, per env, a
    sphere light (env 0's without a translate op, so the reset adds one), the object, table,
    robot arm and board shaders. The object shader is a PreviewSurface carrying
    ``inputs:diffuseColor``, which the tint overwrites only where it exists. Returns the board
    prim paths."""
    dome = UsdLux.DomeLight.Define(stage, "/World/Light")
    UsdGeom.Xformable(dome).AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    UsdGeom.Xform.Define(stage, "/World/ground")
    boards = []
    for i in range(N):
        root = f"/World/envs/env_{i}"
        light = UsdLux.SphereLight.Define(stage, f"{root}/sphere_light")
        if i:
            UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
        UsdGeom.Xform.Define(stage, f"{root}/object")
        for shader in (
            f"{root}/object/Shader",
            f"{root}/table/Looks/OmniPBR/Shader",
            f"{root}/board/board/Looks/mat/Shader",
        ):
            UsdShade.Shader.Define(stage, shader)
        UsdShade.Shader.Get(stage, f"{root}/object/Shader").CreateInput(
            "diffuseColor", Sdf.ValueTypeNames.Color3f
        )
        # the arm asset's shader carries its typed inputs; the randomizer only sets them
        arm = UsdShade.Shader.Define(stage, f"{root}/Robot/{ROBOT_SHADER}")
        for name in ("reflection_roughness_constant", "metallic_constant", "specular_level"):
            arm.CreateInput(name, Sdf.ValueTypeNames.Float)
        boards.append(f"{root}/board/board")
    return boards


def _textures(tmp_path: Path) -> dict[str, str]:
    for name in ("dome/sky.exr", "objects/a.png", "tables/wood.png"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    return dict(
        dome_light_textures_dir=str(tmp_path / "dome"),
        object_textures_dir=str(tmp_path / "objects"),
        table_textures_dir=str(tmp_path / "tables"),
    )


def _randomizer(
    env: SimpleNamespace, tmp_path: Path, renderer_type: str
) -> tuple[VisualRandomizationNode, CameraSourceNode]:
    """Every randomization pass on, each drawn on every reset."""
    camera_cfg = resolve_camera_rig(
        RIZON_SHARPA_CELL.profile_cfg.name,
        {"left": RS_LEFT_CAMERA},
        fabric_camera_mounts=(),
        renderer_cfg=None,
    ).source_cfgs["left"]
    with build("ovrtx", info=INFO):
        tick = Tick()
        camera = camera_cfg.make(env, parent=None, refresh_on=tick.tick)
        fixture = fixture_cfg().make(env, refresh_on=tick.tick)
        node = VisualRandomizationNodeCfg(
            num_adr_increments=50,
            renderer_type=renderer_type,
            randomize_sphere_light=True,
            randomize_board_materials=True,
            randomize_table_metallic=True,
            tint_color_constant=True,
            robot_shader_subpaths=(ROBOT_SHADER,),
            table_shader_subpath=TABLE_SHADER,
            dome_light_probability=1.0,
            board_flat_color_probability=0.5,
            texture_curriculum_full_from_start=True,
            **_textures(tmp_path),
        ).make(
            env,
            adr_increments=external("adr_increments", shape=()),
            fixture=fixture,
            camera=camera,
        )
    fixture._board_prim_paths = tuple(_author_scene(sim_utils.get_current_stage()))
    return node, camera


def _authored(stage: Usd.Stage) -> dict[str, object]:
    return {
        str(attribute.GetPath()): attribute.Get()
        for prim in stage.Traverse()
        for attribute in prim.GetAttributes()
        if attribute.HasAuthoredValue()
    }


def test_every_randomized_write_is_published_once_per_reset(
    renderer_module: ModuleType, stage: Usd.Stage, tmp_path: Path
) -> None:
    renderer = FakeDextrahOVRTXRenderer()
    asked: list[object] = []
    node, camera = _randomizer(_env(renderer, asked), tmp_path, "ovrtx")
    updates = renderer.scene_updates

    before = _authored(stage)
    node.reset()  # first-reset setup: the initial dome texture and the hidden ground
    assert asked == [camera.cfg.renderer_cfg]
    for env_ids in (torch.arange(N), torch.tensor([2, 0])):
        node.reset(env_ids)
    assert updates.pending == []
    assert len(updates.flushes) == 3

    published = {path: value for flush in updates.flushes for path, value in flush}
    after = _authored(stage)
    # an added translate op also authors xformOpOrder: a recorded xformOp publishes the
    # prim's whole local transform, so the order needs no record of its own
    changed = {
        path
        for path, value in after.items()
        if before.get(path) != value and not path.endswith(".xformOpOrder")
    }
    # the renderer gets exactly what changed on the stage, with the stage's final value
    assert changed == published.keys()
    for path, value in published.items():
        # the stage keeps float inputs in single precision and a texture as an asset path
        actual = after[path].path if isinstance(after[path], Sdf.AssetPath) else after[path]
        expected = pytest.approx(value, rel=1e-6) if isinstance(value, float) else value
        assert actual == expected, path
    # every pass wrote: the dome, the ground, and each env's light and shaders
    setup = dict(updates.flushes[0])
    assert setup.keys() == {"/World/Light.inputs:texture:file", "/World/ground.visibility"}
    written_prims = {path.rsplit(".", 1)[0] for path in published}
    for i in range(N):
        root = f"/World/envs/env_{i}"
        assert f"{root}/object/Shader.inputs:diffuseColor" in published
        assert {
            f"{root}/sphere_light",
            f"{root}/object/Shader",
            f"{root}/table/Looks/OmniPBR/Shader",
            f"{root}/Robot/{ROBOT_SHADER}",
            f"{root}/board/board/Looks/mat/Shader",
        } <= written_prims
    assert "/World/envs/env_0/sphere_light.xformOp:translate" in published
    # a partial reset publishes only its own envs
    partial = {path.rsplit(".", 1)[0] for path, _ in updates.flushes[2]}
    partial_envs = {path.split("/")[3] for path in partial if path.startswith("/World/envs/")}
    assert partial_envs == {"env_0", "env_2"}


def test_a_renderer_without_the_adapter_is_refused(
    renderer_module: ModuleType, stage: Usd.Stage, tmp_path: Path
) -> None:
    node, _ = _randomizer(_env(object(), []), tmp_path, "ovrtx")
    with pytest.raises(TypeError, match="camera 'left' renders with object"):
        node.reset()


def test_other_renderers_look_up_no_adapter(stage: Usd.Stage, tmp_path: Path) -> None:
    asked: list[object] = []
    node, _ = _randomizer(_env(FakeDextrahOVRTXRenderer(), asked), tmp_path, "isaac_rtx")
    node.reset()
    node.reset(torch.arange(N))
    assert asked == []
    texture = _authored(stage)[
        "/World/envs/env_1/table/Looks/OmniPBR/Shader.inputs:diffuse_texture"
    ]
    assert texture.path == str(tmp_path / "tables" / "wood.png")
