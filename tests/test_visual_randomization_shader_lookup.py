"""VisualRandomizationNode shader lookup:
asset exports nest their materials at different depths (FMB pegs:
Looks/DefaultMaterial/Shader beside baseLink; the test tube union body:
baseLink/Looks/mat_N/PreviewSurface). The lookup must find the Shader prims
wherever they sit and the typed-attribute setter must work inside an
Sdf.ChangeBlock on any target."""

import pytest

pxr = pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdShade  # noqa: E402

from dextrah.nodes.scene.visual_randomization import VisualRandomizationNode  # noqa: E402


def _node(catalog_library: bool):
    """A node over a fake env: the catalog / union library marks itself with
    env._mesh_object_asset_signature (the mesh object source in catalog mode);
    the objects_dir / primitive libraries leave it unset. The renderer is not
    OVRTX, so no scene-update adapter records the writes."""
    from types import SimpleNamespace

    node = object.__new__(VisualRandomizationNode)
    node._UsdShade = UsdShade
    node._Sdf = Sdf
    node._ovrtx_updates = None
    node.env = (
        SimpleNamespace(_mesh_object_asset_signature=(("tube", "0" * 64),))
        if catalog_library
        else SimpleNamespace()
    )
    return node


def _stage():
    st = Usd.Stage.CreateInMemory()
    # tube union body: untyped Looks at the root, materials under baseLink
    st.DefinePrim("/tube", "Xform")
    st.DefinePrim("/tube/Looks")
    st.DefinePrim("/tube/baseLink", "Xform")
    st.DefinePrim("/tube/baseLink/Looks", "Scope")
    for i in range(2):
        UsdShade.Material.Define(st, f"/tube/baseLink/Looks/mat_{i}")
        UsdShade.Shader.Define(st, f"/tube/baseLink/Looks/mat_{i}/PreviewSurface")
    # FMB peg: Looks beside baseLink, one shader
    st.DefinePrim("/peg", "Xform")
    st.DefinePrim("/peg/Looks", "Scope")
    UsdShade.Material.Define(st, "/peg/Looks/DefaultMaterial")
    UsdShade.Shader.Define(st, "/peg/Looks/DefaultMaterial/Shader")
    st.DefinePrim("/peg/baseLink", "Xform")
    # an object with no shader at all
    st.DefinePrim("/bare", "Xform")
    st.DefinePrim("/bare/baseLink", "Xform")
    return st


def test_catalog_library_randomizes_every_shader_under_the_object():
    """The union bodies carry several materials nested under baseLink (the
    tube: six in the real asset); the catalog path paints all of them, found
    at any depth."""
    st, node = _stage(), _node(catalog_library=True)
    tube = st.GetPrimAtPath("/tube")
    shaders = node._shader_targets(tube)
    assert [str(p.GetPath()) for p in shaders] == [
        "/tube/baseLink/Looks/mat_0/PreviewSurface",
        "/tube/baseLink/Looks/mat_1/PreviewSurface",
    ]
    assert all(p.GetTypeName() == "Shader" for p in shaders)
    with pytest.raises(ValueError, match="no Shader prim under /bare"):
        node._shader_targets(st.GetPrimAtPath("/bare"))


def test_non_catalog_libraries_paint_one_shader_per_object():
    """objects_dir / primitive libraries (the stereo recipes, the registered
    Pose-Lift-Distill student) paint one shader per object: the first direct Shader
    child, or the result of a depth-three walk. This fixes which prim is painted
    and how many random draws each environment consumes."""
    st, node = _stage(), _node(catalog_library=False)
    peg = st.GetPrimAtPath("/peg")
    assert [str(p.GetPath()) for p in node._shader_targets(peg)] == [
        "/peg/Looks/DefaultMaterial/Shader"
    ]
    # first direct Shader child, else the fixed-depth walk — which lands on
    # whatever sits three levels down (for
    # the real tube union body a Material prim, the failure this guards against) or on
    # nothing at all; the catalog path therefore does not use it
    assert str(node._find_shader_prim(peg).GetPath()) == "/peg/Looks/DefaultMaterial/Shader"
    with pytest.raises(IndexError):
        node._find_shader_prim(st.GetPrimAtPath("/tube"))


def test_set_or_create_types_inputs_inside_a_change_block():
    st, node = _stage(), _node(catalog_library=True)
    shader = st.GetPrimAtPath("/tube/baseLink/Looks/mat_0/PreviewSurface")
    material = st.GetPrimAtPath("/tube/baseLink/Looks/mat_0")
    with Sdf.ChangeBlock():
        node._set_or_create(
            shader,
            shader.GetPropertyNames(),
            "diffuse_texture",
            Sdf.AssetPath("tex.png"),
            Sdf.ValueTypeNames.Asset,
        )
        # a Material target (what the depth-three walk can return) is typed attribute-wise
        node._set_or_create(
            material,
            material.GetPropertyNames(),
            "diffuse_tint",
            pxr.Gf.Vec3f(0.5, 0.25, 0.125),
            Sdf.ValueTypeNames.Color3f,
        )
    assert shader.GetAttribute("inputs:diffuse_texture").Get().path == "tex.png"
    assert shader.GetAttribute("inputs:diffuse_texture").GetTypeName() == Sdf.ValueTypeNames.Asset
    assert material.GetAttribute("inputs:diffuse_tint").GetTypeName() == Sdf.ValueTypeNames.Color3f
