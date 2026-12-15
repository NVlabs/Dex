"""Program object prototypes receive the renderer-specific Kit-free material."""

from pathlib import Path
from types import SimpleNamespace

import isaaclab.assets
import isaaclab.sim as sim_utils
import pytest
from PIL import Image
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from dextrah.nodes.scene import mesh_object
from dextrah.nodes.scene.mesh_object import IsaacMeshObject, MeshObjectSourceNode
from dextrah.program.mesh_colliders import AuthoredMeshHull


@pytest.mark.parametrize("with_texture", [False, True])
@pytest.mark.parametrize("renderer", ["newton_warp", "isaac_rtx"])
def test_prototype_material_without_kit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_texture: bool,
    renderer: str,
) -> None:
    asset_dir = tmp_path / "objects" / "USD" / "cube"
    asset_dir.mkdir(parents=True)
    source = Usd.Stage.CreateNew(str(asset_dir / "cube.usd"))
    root = UsdGeom.Xform.Define(source, "/Object").GetPrim()
    source.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    # Match the material layout used by the object catalog's texture authoring.
    material = UsdShade.Material.Define(source, "/Object/Looks/Material")
    shader = UsdShade.Shader.Define(source, "/Object/Looks/Material/Shader")
    shader.CreateIdAttr("OmniPBR")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    cube = UsdGeom.Cube.Define(source, "/Object/Cube")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    source.GetRootLayer().Save()

    texture_dir = tmp_path / "distillation_textures" / "object_textures"
    texture_dir.mkdir(parents=True)
    texture_path = texture_dir / "albedo.png"
    if with_texture:
        Image.new("RGB", (2, 2), "red").save(texture_path)
    # The objects and distillation_textures trees, each under tmp_path.
    monkeypatch.setattr(mesh_object, "tree_file", lambda tree, relative: tmp_path / tree / relative)
    # Scene authoring is CPU-only; do not create a physics simulation/view.
    monkeypatch.setattr(isaaclab.assets, "RigidObject", lambda cfg: SimpleNamespace(cfg=cfg))
    env = SimpleNamespace(
        cfg=SimpleNamespace(
            objects_dir="objects", renderer_cfg=SimpleNamespace(renderer_type=renderer)
        ),
        num_envs=1,
        device="cpu",
        scene=SimpleNamespace(rigid_objects={}),
    )
    node = SimpleNamespace(
        env=env,
        cfg=SimpleNamespace(
            spawn_frame=None,
            lift_base_quat=None,
            usd_path=None,
            usd_subprim_path="",
            object_scale_min=1.0,
            object_scale_max=1.0,
            collision_props=None,
            entity_name="object",
            # MeshObjectSourceNode: one catalog-free objects_dir library
            activate_contact_sensors=False,
            object_catalog_path=None,
            object_names=None,
            objects_dir="objects",
            renderer_type=renderer,
            newton_collider=AuthoredMeshHull(),
        ),
        spawn_objects_per_env=False,
        _resolve_object_subdirs=lambda directory: ["cube"],
        _ensure_env_wrapper_xform=lambda *args: None,
        _publish_object_asset_ids=lambda *args: None,
        _backend=IsaacMeshObject(),
        _newton_collider=AuthoredMeshHull(),
    )
    for name in (
        "_prepare_object_library",
        "_resolve_object_library",
        "_resolve_objects_dir_library",
    ):
        setattr(node, name, getattr(MeshObjectSourceNode, name).__get__(node))
    stage = Usd.Stage.CreateInMemory()
    with sim_utils.use_stage(stage):
        MeshObjectSourceNode._setup_scene_clone_plan(node)

    prototype = "/World/envs/env_0/object/grasp_object"
    bound, _ = UsdShade.MaterialBindingAPI(
        stage.GetPrimAtPath(f"{prototype}/Cube")
    ).ComputeBoundMaterial()
    bound_shader = bound.ComputeSurfaceSource()[0]
    if renderer == "newton_warp":
        assert bound_shader.GetIdAttr().Get() == "UsdPreviewSurface"
        assert tuple(bound_shader.GetInput("diffuseColor").Get()) == (1.0, 1.0, 1.0)
        assert tuple(bound_shader.GetInput("emissiveColor").Get()) == (0.0, 0.0, 0.0)
        if with_texture:
            source_shader = UsdShade.Shader(
                stage.GetPrimAtPath(f"{prototype}/Looks/Material/Shader")
            )
            assert source_shader.GetInput("diffuse_texture").Get().path == str(texture_path)
    else:
        assert bound_shader.GetIdAttr().Get() == "OmniPBR"
