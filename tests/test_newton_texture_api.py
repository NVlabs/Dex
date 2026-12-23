"""Exercise the bundled Newton patch without modifying the installed dependency."""

import ast
import gc
import os
import shutil
import subprocess
import sys
import weakref
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

newton = pytest.importorskip("newton")
from newton._src.render.types import TextureData  # noqa: E402

PATCH = Path(__file__).parents[1] / "patches/newton_texture_updates.patch"


@pytest.fixture
def stock_site(tmp_path: Path) -> Path:
    """Copy the two dependency sources, normalizing an already patched install."""
    site = Path(newton.__file__).parent.parent
    for relative in (
        "newton/_src/render/render_context.py",
        "newton/_src/sensors/sensor_camera.py",
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(site / relative, target)
    reversed_check = subprocess.run(
        ["git", "apply", "--reverse", "--check", str(PATCH)], cwd=tmp_path, capture_output=True
    )
    if reversed_check.returncode == 0:
        subprocess.run(["git", "apply", "--reverse", str(PATCH)], cwd=tmp_path, check=True)
    return tmp_path


@pytest.fixture
def context(stock_site: Path) -> SimpleNamespace:
    """Execute patched owner methods with actual Warp descriptor and index buffers."""
    tmp_path = stock_site
    subprocess.run(["git", "apply", str(PATCH)], cwd=tmp_path, check=True)
    source = ast.parse((tmp_path / "newton/_src/render/render_context.py").read_text())
    owner = next(
        node
        for node in source.body
        if isinstance(node, ast.ClassDef) and node.name == "RenderContext"
    )
    methods = [
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"get_texture_data", "update_texture_data"}
    ]
    module = ast.Module(body=methods, type_ignores=[])
    namespace = {"np": np, "wp": wp, "TextureData": TextureData, "Sequence": Sequence}
    exec(compile(module, str(PATCH), "exec"), namespace)  # noqa: S102

    class Owner(SimpleNamespace):
        get_texture_data = namespace["get_texture_data"]
        update_texture_data = namespace["update_texture_data"]

    descriptor = TextureData()
    descriptor.repeat = wp.vec2f(1.0, 1.0)
    return Owner(
        device=wp.get_device("cpu"),
        model=SimpleNamespace(shape_count=2),
        _texture_data_source=[descriptor],
        _texture_data=wp.array([descriptor], dtype=TextureData, device="cpu"),
        _shape_texture_ids=wp.array([-1, -1], dtype=wp.int32, device="cpu"),
        _render_state=SimpleNamespace(has_shape_textures=False, has_triangle_mesh_textures=True),
        _variant_rows=None,
        _shape_texture_override=None,
    )


def test_texture_update_keeps_addresses_and_reports_specialization(
    context: SimpleNamespace,
) -> None:
    textures, ids = context.get_texture_data()
    texture_ptr = context._texture_data.ptr
    ids_ptr = context._shape_texture_ids.ptr
    ids[0] = 0
    assert context.update_texture_data(textures, ids)
    textures[0] = TextureData()
    textures[0].repeat = wp.vec2f(3.0, 4.0)
    assert not context.update_texture_data(textures, ids)
    assert context._texture_data.ptr == texture_ptr
    assert context._shape_texture_ids.ptr == ids_ptr
    np.testing.assert_array_equal(context._texture_data.numpy()["repeat"], [[3.0, 4.0]])
    np.testing.assert_array_equal(context._shape_texture_ids.numpy(), [0, -1])
    assert context.update_texture_data(None, np.array([-1, -1]))
    assert context._render_state.has_triangle_mesh_textures


def test_append_preserves_existing_slots_and_snapshot_is_independent(
    context: SimpleNamespace,
) -> None:
    textures, ids = context.get_texture_data()
    original = textures[0]
    textures.append(TextureData())
    ids[1] = 1
    assert len(context._texture_data_source) == 1
    np.testing.assert_array_equal(context._shape_texture_ids.numpy(), [-1, -1])
    assert context.update_texture_data(textures, ids)
    assert context._texture_data_source[0] is original
    assert context._texture_data_source[1] is textures[1]
    assert len(context._texture_data) == 2


def test_variant_override_retains_buffer_and_whole_assignment(context: SimpleNamespace) -> None:
    context._variant_rows = wp.array([0], dtype=wp.int32, device="cpu")
    assert context.update_texture_data(None, np.array([0, -1]))
    pointer = context._shape_texture_override.ptr
    assert not context.update_texture_data(None, np.array([-1, 0]))
    assert context._shape_texture_override.ptr == pointer
    np.testing.assert_array_equal(context._shape_texture_override.numpy(), [-1, 0])


@pytest.mark.parametrize(
    "ids", [np.array([0]), np.array([0.5, -1]), np.array([-2, -1]), np.array([1, -1])]
)
def test_invalid_ids_fail_before_writes(context: SimpleNamespace, ids: np.ndarray) -> None:
    with pytest.raises(ValueError, match="shape_texture_ids"):
        context.update_texture_data(None, ids)
    np.testing.assert_array_equal(context._shape_texture_ids.numpy(), [-1, -1])
    assert not context._render_state.has_shape_textures


def test_referenced_texture_slots_cannot_be_removed(context: SimpleNamespace) -> None:
    with pytest.raises(ValueError, match="remove existing texture slots"):
        context.update_texture_data([], np.array([-1, -1]))
    assert len(context._texture_data_source) == 1


def test_owner_retains_texture_resource_after_caller_releases_it(context: SimpleNamespace) -> None:
    texture = wp.Texture2D(
        np.zeros((2, 2, 4), dtype=np.uint8), dtype=wp.uint8, num_channels=4, device="cpu"
    )
    descriptor = TextureData()
    descriptor.texture = texture
    resource = weakref.ref(texture)
    context.update_texture_data([descriptor], np.array([0, -1]))
    del texture, descriptor
    gc.collect()
    assert resource() is not None
    snapshot, _ = context.get_texture_data()
    assert snapshot[0].texture is resource()


def test_sensor_public_api_delegates_to_owner(context: SimpleNamespace, stock_site: Path) -> None:
    source = ast.parse((stock_site / "newton/_src/sensors/sensor_camera.py").read_text())
    sensor = next(
        node
        for node in source.body
        if isinstance(node, ast.ClassDef) and node.name == "SensorCamera"
    )
    methods = [
        node
        for node in sensor.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"get_texture_data", "update_texture_data"}
    ]
    namespace = {"np": np, "TextureData": TextureData, "Sequence": Sequence}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(PATCH), "exec"), namespace)  # noqa: S102
    camera = SimpleNamespace(_render_context=context)
    descriptors, ids = namespace["get_texture_data"](camera)
    ids[0] = 0
    assert namespace["update_texture_data"](camera, descriptors, ids)
    np.testing.assert_array_equal(context._shape_texture_ids.numpy(), [0, -1])


@pytest.fixture
def installation(stock_site: Path) -> tuple[Path, dict[str, str]]:
    root = stock_site / "checkout with spaces"
    script = root / "scripts/apply_isaac_patches.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(PATCH.parent.parent / "scripts/apply_isaac_patches.sh", script)
    (root / "patches").mkdir()
    shutil.copyfile(PATCH, root / "patches" / PATCH.name)
    (stock_site / "newton/__init__.py").write_text("")
    metadata = stock_site / "newton-1.9.0.dist-info/METADATA"
    metadata.parent.mkdir()
    metadata.write_text("Metadata-Version: 2.1\nName: newton\nVersion: 1.9.0\n")
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        "PYTHONPATH": str(stock_site),
        "VIRTUAL_ENV": str(root),
    }
    return script, env


def test_installer_is_idempotent(installation: tuple[Path, dict[str, str]]) -> None:
    script, env = installation
    first = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True)
    assert first.returncode == 0, first.stderr
    assert ": applied" in first.stdout
    second = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True)
    assert second.returncode == 0, second.stderr
    assert "already applied" in second.stdout


@pytest.mark.parametrize("failure", ["version", "conflict"])
def test_installer_refuses_mismatches_without_writes(
    installation: tuple[Path, dict[str, str]], stock_site: Path, failure: str
) -> None:
    script, env = installation
    if failure == "version":
        (stock_site / "newton-1.9.0.dist-info/METADATA").write_text(
            "Name: newton\nVersion: 1.8.0\n"
        )
    elif failure == "conflict":
        (stock_site / "newton/_src/render/render_context.py").write_text("conflicting source\n")
    else:
        raise AssertionError(failure)
    paths = [
        stock_site / "newton/_src/render/render_context.py",
        stock_site / "newton/_src/sensors/sensor_camera.py",
    ]
    before = [path.read_bytes() for path in paths]
    result = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert "ERROR" in result.stderr
    assert [path.read_bytes() for path in paths] == before
