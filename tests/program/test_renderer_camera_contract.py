"""Camera projection and robot texture behavior across supported renderers.

Fixed cameras use measured intrinsics on Isaac RTX and a centered projection on
OVRTX/Newton Warp. Wrist intrinsics require Isaac RTX. Newton Warp renders
UDIM-textured robot meshes through a baked atlas on a copy of the robot cfg.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import Tick, build, external
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade

from dextrah.assets import newton_visuals
from dextrah.assets.newton_visuals import binds_udim_albedo
from dextrah.assets.tree_paths import local_path
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.program.bases import Info
from dextrah.robots import robot_cell
from dextrah.sensors.camera import (
    OpenCvFisheyeLens,
    fixed_camera_intrinsics,
    require_intrinsics_renderer,
)
from dextrah.sensors.camera_params import mounted_camera_params
from tests.program.conftest import CASES, TaskCase, fake_env_for
from tests.program.test_scene_nodes_reset import install_recorder

RENDERERS = {
    "isaac_rtx": DextrahRendererCfg().default,
    "ovrtx": DextrahRendererCfg().ovrtx,
    "newton_warp": DextrahRendererCfg().newton_renderer,
}
VISION_CASES = [case for case in CASES if case.cfg_factory().cameras]
WRIST_CASES = [case for case in VISION_CASES if "wrist" in case.cfg_factory().cameras]
K = {"left": ((100.0, 0.0, 79.5), (0.0, 100.0, 59.5), (0.0, 0.0, 1.0))}


def _camera(cfg, stream):
    """Independent cell calibration of a declared stream."""
    return robot_cell(cfg.profile_cfg.name).cameras[cfg.cameras[stream].camera]


def _build(case, renderer: str):
    cfg = case.cfg_factory()
    env = fake_env_for(cfg)
    env.cfg.renderer_cfg = RENDERERS[renderer]
    return cfg, cfg.build_program(env).graph.nodes


def _spawns_per_env(case) -> bool:
    """The task's explicitly declared object spawn mode."""
    cfg = case.cfg_factory()
    fake_env_for(cfg)
    return cfg.spawns_objects_per_env()


def _has_fisheye(case: TaskCase) -> bool:
    cfg = case.cfg_factory()
    return any(isinstance(_camera(cfg, name).lens, OpenCvFisheyeLens) for name in cfg.cameras)


def test_drift_renderer_presets_are_the_three_renderers() -> None:
    assert {name: cfg.renderer_type for name, cfg in RENDERERS.items()} == {
        name: name for name in RENDERERS
    }
    # the cases cover a measured-K rig (RS), a pinhole rig (KA) and the wrist rig
    fixed = [
        (cfg, name)
        for cfg in (case.cfg_factory() for case in VISION_CASES)
        for name in cfg.cameras
        if name != "wrist"
    ]
    assert {_camera(cfg, name).intrinsic_matrix is None for cfg, name in fixed} == {True, False}
    assert WRIST_CASES


@pytest.mark.parametrize("renderer", RENDERERS)
@pytest.mark.parametrize("case", VISION_CASES, ids=[case.id for case in VISION_CASES])
def test_drift_fixed_camera_projection_follows_the_renderer(case, renderer: str) -> None:
    """isaac_rtx renders the calibration's measured K; ovrtx and newton_warp render the centred
    projection (no K reaches the camera node); a pinhole calibration (KA) is the same on all.
    A task spawning objects per env (RS reposing, pinned by its spec) does not build on
    newton_warp (test_drift_per_env_object_spawning_is_refused_on_newton_warp)."""
    if renderer == "newton_warp" and _spawns_per_env(case):
        with pytest.raises(ValueError, match="spawn_objects_per_env=True.*newton_warp"):
            _build(case, renderer)
        return
    if renderer == "ovrtx" and _has_fisheye(case):
        with pytest.raises(ValueError, match="fisheye camera renders on isaac_rtx or newton_warp"):
            _build(case, renderer)
        return
    cfg, nodes = _build(case, renderer)
    for name in cfg.cameras:
        if name == "wrist":
            continue
        camera, measured = nodes[f"{name}_camera"].cfg, _camera(cfg, name)
        if renderer == "isaac_rtx" or isinstance(measured.lens, OpenCvFisheyeLens):
            expected = (measured.intrinsic_matrix, measured.intrinsics_source_resolution)
        else:
            expected = (None, None)
        assert (camera.intrinsic_matrix, camera.intrinsics_source_resolution) == expected
        for field in ("focal_length_mm", "horizontal_aperture_mm"):
            assert getattr(camera, field) == getattr(measured, field), field
        for field in ("img_width", "img_height"):
            assert getattr(camera, field) == getattr(cfg.cameras[name], field), field


@pytest.mark.parametrize("renderer", ["ovrtx", "newton_warp"])
@pytest.mark.parametrize("case", WRIST_CASES, ids=[case.id for case in WRIST_CASES])
def test_drift_wrist_camera_keeps_refusing_non_rtx(case, renderer: str) -> None:
    """The wrist's measured intrinsics reach the camera node and require Isaac RTX."""
    if renderer == "ovrtx" and _has_fisheye(case):
        # This rig refuses its fixed fisheye before reaching the wrist's setup guard.
        with pytest.raises(ValueError, match="fisheye camera renders on isaac_rtx or newton_warp"):
            _build(case, renderer)
        return
    cfg, nodes = _build(case, renderer)
    wrist = nodes["wrist_camera"].cfg
    record = mounted_camera_params(_camera(cfg, "wrist"))
    assert wrist.intrinsic_matrix == record.intrinsic_matrices()["wrist"] is not None
    with pytest.raises(ValueError, match=f"require renderer_type='isaac_rtx', not '{renderer}'"):
        require_intrinsics_renderer(wrist.intrinsic_matrix is not None, renderer)


@pytest.mark.parametrize("renderer", RENDERERS)
def test_drift_pinhole_calibration_is_unchanged_on_every_renderer(renderer: str) -> None:
    assert fixed_camera_intrinsics(None, None, renderer_type=renderer) == (None, None)


@pytest.mark.parametrize("matrices", [K, None])
def test_drift_unknown_renderer_refused(matrices) -> None:
    """Any other renderer is refused before the calibration is read, with or without a K."""
    with pytest.raises(ValueError, match="'vulkan'.*isaac_rtx.*ovrtx.*newton_warp"):
        fixed_camera_intrinsics(
            matrices, None if matrices is None else (160, 120), renderer_type="vulkan"
        )


def test_drift_unknown_renderer_refused_at_build() -> None:
    (case,) = [
        case for case in VISION_CASES if case.id == "Dextrah-RizonSharpa-Lift-Distill-Program"
    ]
    cfg = case.cfg_factory()
    env = fake_env_for(cfg)
    env.cfg.renderer_cfg = SimpleNamespace(renderer_type="vulkan")
    with pytest.raises(ValueError, match="'vulkan'"):
        cfg.build_program(env)


# ── the robot's texture atlas on newton_warp ─────────────────────────────────

# The program robots whose meshes bind UDIM albedo textures: the Rizon-Sharpa asset (the
# Kuka-Allegro assets bind none, and the bake refuses an asset without them).
UDIM_ROBOT_USDS = {"rizon4s_sharpa_no_spheres_generated.usd"}
ROBOT_USDS = sorted({case.cfg_factory().robot_cfg.spawn.usd_path for case in CASES})
ATLAS = "/machine/cache/newton_visuals/robot.usdc"


@pytest.mark.parametrize("usd_path", ROBOT_USDS, ids=lambda path: path.rsplit("/", 1)[-1])
@pytest.mark.asset_trees("kuka_allegro_usd")
def test_drift_udim_albedo_robots(usd_path: str) -> None:
    assert binds_udim_albedo(local_path(usd_path)) is (Path(usd_path).name in UDIM_ROBOT_USDS)


def _textured_asset(root: Path, *, bound: bool) -> Path:
    """A one-mesh asset whose material's albedo is a UDIM texture, the mesh bound to it or not."""
    textures = root / "textures"
    textures.mkdir(parents=True)
    Image.new("RGB", (4, 4)).save(textures / "albedo.1001.png")
    stage = Usd.Stage.CreateNew(str(root / "robot.usda"))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Robot").GetPrim())
    material = UsdShade.Material.Define(stage, "/Robot/Material")
    shader = UsdShade.Shader.Define(stage, "/Robot/Material/Shader")
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath("./textures/albedo.<UDIM>.png")
    )
    mesh = UsdGeom.Mesh.Define(stage, "/Robot/Mesh")
    if bound:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    return root / "robot.usda"


@pytest.mark.parametrize("bound", [True, False])
def test_drift_udim_albedo_needs_a_bound_mesh(tmp_path: Path, bound: bool) -> None:
    """An unbound UDIM shader is no atlas: the bake would refuse the asset."""
    assert binds_udim_albedo(_textured_asset(tmp_path, bound=bound)) is bound


@pytest.mark.parametrize("renderer", RENDERERS)
@pytest.mark.asset_trees("kuka_allegro_usd")
def test_drift_robot_renders_through_its_atlas_on_newton_warp(
    task_case: TaskCase, renderer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On newton_warp a UDIM-textured robot (Rizon-Sharpa) spawns its baked atlas, on the
    articulation's copy of the robot cfg: the env cfg, and so the run's snapshot, keeps the
    source asset, a Kuka-Allegro ``asset-tree://`` reference unresolved. Kuka-Allegro, and
    every robot on isaac_rtx and ovrtx, spawns its source's bound file."""
    env = fake_env_for(task_case.cfg_factory())
    built = env.cfg.build_program(env).graph.nodes["articulation"].cfg
    # rebuilt on the renderer, not the whole program: a per-env object spawn refuses newton_warp
    cfg = type(built)(**(vars(built) | {"renderer_type": RENDERERS[renderer].renderer_type}))
    source = env.cfg.robot_cfg.spawn.usd_path
    baked = []
    monkeypatch.setattr(
        newton_visuals, "cached_newton_visual_asset", lambda path: baked.append(path) or ATLAS
    )
    recorder = install_recorder(env, monkeypatch)
    with build("articulation", profile=env.profile, info=Info(env.num_envs, "cpu")):
        node = cfg.make(
            env,
            refresh_on=Tick().tick,
            spawn_pos_noise=external("spawn_pos_noise", shape=(), dtype=torch.float32),
            spawn_vel_noise=external("spawn_vel_noise", shape=(), dtype=torch.float32),
        )
    node.setup_scene()

    atlas = renderer == "newton_warp" and Path(source).name in UDIM_ROBOT_USDS
    assert recorder.cfg.spawn.usd_path == (ATLAS if atlas else local_path(source))
    assert baked == ([local_path(source)] if atlas else [])
    assert env.cfg.robot_cfg.spawn.usd_path == source


@pytest.mark.parametrize("renderer", RENDERERS)
def test_drift_per_env_object_spawning_is_refused_on_newton_warp(renderer: str) -> None:
    """The newton_warp renderer has no per-env object texture binding, so per-env
    spawning renders only on isaac_rtx and ovrtx, regardless of the physics backend."""
    # the cfg defaults to the clone plan, so the test turns per-env spawning on to reach the refusal
    task_id = "Dextrah-RizonSharpa-Lift-Distill-Program"
    (case,) = [case for case in VISION_CASES if case.id == task_id]
    assert not _spawns_per_env(case)
    cfg = case.cfg_factory()
    cfg.objects.spawn_per_env = True
    env = fake_env_for(cfg)
    env.cfg.renderer_cfg = RENDERERS[renderer]
    if renderer != "newton_warp":
        cfg.build_program(env)
        return
    with pytest.raises(ValueError, match="spawn_objects_per_env=True.*newton_warp"):
        cfg.build_program(env)
