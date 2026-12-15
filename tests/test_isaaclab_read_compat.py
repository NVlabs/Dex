"""Focused tests for strict Isaac Lab read compatibility helpers."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import warp as wp

import dextrah.physics.reads as compat


def test_importing_array_boundary_does_not_install_isaaclab_warp_hooks():
    # The pure array boundary must remain side-effect free. Scene modules use
    # public PhysX configs, whose upstream imports initialize Warp and its hooks; their
    # separate Kit-free contract is covered by test_kit_free_deploy_surface.py.
    code = textwrap.dedent(
        """\
        import sys

        import warp as wp

        assert "isaaclab.utils.warp" not in sys.modules
        assert "isaaclab.utils.warp.proxy_array" not in sys.modules

        init_calls = []

        def trap_init(*args, **kwargs):
            init_calls.append((args, kwargs))

        wp.init = trap_init
        public_to_torch = wp.to_torch
        private_to_torch = wp._src.torch.to_torch

        import dextrah.physics.reads as compat

        try:
            compat.isaaclab_array_to_torch(object())
        except TypeError:
            pass
        else:
            raise AssertionError("unsupported container unexpectedly converted")

        assert "isaaclab.utils.warp" not in sys.modules
        assert "isaaclab.utils.warp.proxy_array" not in sys.modules
        assert init_calls == []
        assert wp.init is trap_init
        assert wp.to_torch is public_to_torch
        assert wp._src.torch.to_torch is private_to_torch
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, (
        f"subprocess failed with exit code {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


def test_importing_scene_nodes_does_not_replace_warp_functions():
    # Baseline after public schema imports: IsaacLab installs its own ProxyArray
    # hooks there, but Dextrah scene nodes must not add global Warp patches.
    code = textwrap.dedent(
        """\
        import warp as wp
        import dextrah.compat.isaaclab_cfg

        init = wp.init
        public_to_torch = wp.to_torch
        private_to_torch = wp._src.torch.to_torch

        import importlib
        import pkgutil

        import dextrah.nodes.scene as scene

        leaves = [m.name for m in pkgutil.iter_modules(scene.__path__)]
        assert leaves
        for leaf in leaves:
            importlib.import_module(f"dextrah.nodes.scene.{leaf}")

        assert wp.init is init
        assert wp.to_torch is public_to_torch
        assert wp._src.torch.to_torch is private_to_torch
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


# Returns Any on purpose. These fakes stand in for a real Articulation or
# RigidObject, but pyright does not structurally match SimpleNamespace against
# the reader Protocols, so an honest return type here would make every call
# site an error without saying anything true about the test.
def _articulation(*, root_view=None, data=None, num_instances=2, num_joints=3, num_bodies=4) -> Any:
    return SimpleNamespace(
        root_view=SimpleNamespace() if root_view is None else root_view,
        data=SimpleNamespace() if data is None else data,
        num_instances=num_instances,
        num_joints=num_joints,
        num_bodies=num_bodies,
    )


def _raise_not_implemented() -> None:
    raise NotImplementedError


def _proxy_array(value: torch.Tensor):
    isaaclab_warp = pytest.importorskip("isaaclab.utils.warp")
    proxy_type = getattr(isaaclab_warp, "ProxyArray", None)
    if proxy_type is None:
        pytest.skip("isaaclab.utils.warp.ProxyArray is unavailable")
    return proxy_type(wp.from_torch(value))


class _NotImplementedMassData:
    @property
    def body_mass(self) -> torch.Tensor:
        raise NotImplementedError


def _register_proxy_array_type(monkeypatch, proxy_type) -> None:
    monkeypatch.setitem(
        sys.modules,
        "isaaclab.utils.warp",
        SimpleNamespace(ProxyArray=proxy_type),
    )


# Container normalization


def test_isaaclab_array_to_torch_accepts_torch_tensor():
    value = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)

    assert compat.isaaclab_array_to_torch(value) is value


def test_isaaclab_array_to_torch_accepts_warp_array():
    expected = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    wp.init()
    warp_value = wp.from_torch(expected)

    torch.testing.assert_close(compat.isaaclab_array_to_torch(warp_value), expected)


def test_isaaclab_array_to_torch_lazily_resolves_exact_proxy_array_on_first_use():
    expected = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    proxy = _proxy_array(expected)

    assert compat.isaaclab_array_to_torch(proxy) is proxy.torch


def test_isaaclab_array_to_torch_rejects_duck_typed_torch_attribute():
    class DuckArray:
        torch = torch.ones(2, 3)

    with pytest.raises(TypeError, match="Unsupported joint position container"):
        compat.isaaclab_array_to_torch(DuckArray(), name="joint position")


def test_isaaclab_array_to_torch_applies_requested_device_and_dtype():
    value = torch.ones(2, 3, dtype=torch.float64)

    converted = compat.isaaclab_array_to_torch(value, device="cpu", dtype=torch.float32)

    assert converted.device.type == "cpu"
    assert converted.dtype is torch.float32


def test_isaaclab_array_to_torch_reads_proxy_property_once(monkeypatch):
    class FakeProxyArray:
        def __init__(self, value):
            self.value = value
            self.calls = 0

        @property
        def torch(self):
            self.calls += 1
            return self.value

    _register_proxy_array_type(monkeypatch, FakeProxyArray)
    proxy = FakeProxyArray(torch.ones(2, 3))

    assert compat.isaaclab_array_to_torch(proxy) is proxy.value
    assert proxy.calls == 1


def test_isaaclab_array_to_torch_rejects_proxy_with_non_tensor_value(monkeypatch):
    class FakeProxyArray:
        torch = object()

    _register_proxy_array_type(monkeypatch, FakeProxyArray)

    with pytest.raises(TypeError, match="expected torch.Tensor"):
        compat.isaaclab_array_to_torch(FakeProxyArray(), name="joint position")


# Backend observable reads


def test_physx_joint_limits_read_root_view_without_touching_data():
    expected = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    calls = {"root": 0}

    def get_limits():
        calls["root"] += 1
        return expected

    class TrapData:
        def __getattr__(self, name):
            raise AssertionError(f"unexpected data access: {name}")

    articulation = _articulation(
        root_view=SimpleNamespace(get_dof_limits=get_limits),
        data=TrapData(),
    )

    assert compat.read_joint_position_limits(articulation, backend="physx") is expected
    assert calls == {"root": 1}


def test_newton_joint_limits_read_data_proxy_array_without_touching_root_view():
    expected = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)

    def trap():
        raise AssertionError("Newton must not read the PhysX root view")

    articulation = _articulation(
        root_view=SimpleNamespace(get_dof_limits=trap),
        data=SimpleNamespace(joint_pos_limits=_proxy_array(expected)),
    )

    torch.testing.assert_close(
        compat.read_joint_position_limits(articulation, backend="newton"), expected
    )


@pytest.mark.parametrize(
    ("backend", "articulation_kwargs", "match"),
    [
        ("physx", {}, "does not provide joint position limits"),
        (
            "physx",
            {"root_view": SimpleNamespace(get_dof_limits=_raise_not_implemented)},
            "not implemented",
        ),
        (
            "physx",
            {"root_view": SimpleNamespace(get_dof_limits=lambda: None)},
            "returned no data",
        ),
        ("newton", {}, "does not provide joint_pos_limits"),
        (
            "newton",
            {"data": SimpleNamespace(joint_pos_limits=None)},
            "returned no data",
        ),
    ],
)
def test_joint_limits_fail_closed_per_backend(backend, articulation_kwargs, match):
    """Neither backend may silently read the other's joint-limit source."""
    articulation = _articulation(**articulation_kwargs)

    with pytest.raises(compat.UnsupportedBackendObservableError, match=match):
        compat.read_joint_position_limits(articulation, backend=backend)


def test_joint_limits_reject_wrong_shape():
    articulation = _articulation(
        root_view=SimpleNamespace(get_dof_limits=lambda: torch.zeros(2, 3)),
    )

    with pytest.raises(ValueError, match=r"expected \(2, 3, 2\)"):
        compat.read_joint_position_limits(articulation, backend="physx")


def test_joint_limits_propagate_unexpected_backend_failure():
    def get_limits():
        raise RuntimeError("joint limit backend failure")

    articulation = _articulation(root_view=SimpleNamespace(get_dof_limits=get_limits))

    with pytest.raises(RuntimeError, match="joint limit backend failure"):
        compat.read_joint_position_limits(articulation, backend="physx")


@pytest.mark.parametrize(
    "raw_shape",
    [(2, 1), (2, 1, 1)],
)
def test_physx_masses_use_root_view_and_normalize_supported_shapes(raw_shape):
    expected = torch.tensor([[1.0], [2.0]])
    raw = expected.reshape(raw_shape)

    class TrapData:
        @property
        def body_mass(self):
            raise AssertionError("PhysX must preserve the live root-view mass source")

    asset = _articulation(
        root_view=SimpleNamespace(get_masses=lambda: raw),
        data=TrapData(),
        num_joints=0,
        num_bodies=1,
    )

    actual = compat.read_rigid_body_masses(asset, backend="physx")

    assert tuple(actual.shape) == (2, 1)
    torch.testing.assert_close(actual, expected)


def test_physx_masses_read_live_root_view_value_each_time():
    current = {"value": torch.tensor([[1.0], [2.0]])}
    calls = 0

    def get_masses():
        nonlocal calls
        calls += 1
        return current["value"]

    asset = _articulation(
        root_view=SimpleNamespace(get_masses=get_masses),
        num_joints=0,
        num_bodies=1,
    )

    first = compat.read_rigid_body_masses(asset, backend="physx").clone()
    current["value"] = torch.tensor([[3.0], [4.0]])
    second = compat.read_rigid_body_masses(asset, backend="physx")

    assert calls == 2
    torch.testing.assert_close(first, torch.tensor([[1.0], [2.0]]))
    torch.testing.assert_close(second, torch.tensor([[3.0], [4.0]]))


def test_newton_masses_use_data_body_mass_proxy_fallback():
    expected = torch.tensor([[1.0], [2.0]])
    raw = expected.unsqueeze(-1)

    class TrapRootView:
        def get_masses(self):
            raise AssertionError("Newton must not read the PhysX root-view getter")

    asset = _articulation(
        root_view=TrapRootView(),
        data=SimpleNamespace(body_mass=_proxy_array(raw)),
        num_joints=0,
        num_bodies=1,
    )

    actual = compat.read_rigid_body_masses(asset, backend="newton")

    assert tuple(actual.shape) == (2, 1)
    torch.testing.assert_close(actual, expected)


def test_newton_masses_reject_none_body_mass_with_domain_error():
    asset = _articulation(
        data=SimpleNamespace(body_mass=None),
        num_joints=0,
        num_bodies=1,
    )

    with pytest.raises(compat.UnsupportedBackendObservableError) as exc_info:
        compat.read_rigid_body_masses(asset, backend="newton")

    assert type(exc_info.value) is compat.UnsupportedBackendObservableError
    assert str(exc_info.value) == "Newton rigid-body data body_mass returned no data"


@pytest.mark.parametrize(
    ("getter", "message"),
    [
        (None, "does not provide"),
        (_raise_not_implemented, "not implemented"),
        (lambda: None, "returned no data"),
    ],
)
def test_physx_masses_reject_unavailable_root_view_getter(getter, message):
    asset = _articulation(
        root_view=SimpleNamespace(get_masses=getter),
        num_joints=0,
        num_bodies=1,
    )

    with pytest.raises(compat.UnsupportedBackendObservableError, match=message):
        compat.read_rigid_body_masses(asset, backend="physx")


@pytest.mark.parametrize("data", [SimpleNamespace(), _NotImplementedMassData()])
def test_newton_masses_reject_unavailable_data(data):
    asset = _articulation(data=data, num_joints=0, num_bodies=1)

    with pytest.raises(
        compat.UnsupportedBackendObservableError,
        match=r"does not provide body_mass",
    ):
        compat.read_rigid_body_masses(asset, backend="newton")


def test_rigid_body_masses_reject_ambiguous_shape():
    asset = _articulation(
        root_view=SimpleNamespace(get_masses=lambda: torch.zeros(2, 1, 2)),
        num_joints=0,
        num_bodies=1,
    )

    with pytest.raises(ValueError, match=r"expected \(2, 1\)"):
        compat.read_rigid_body_masses(asset, backend="physx")


def test_readers_reject_unknown_backend():
    articulation = _articulation()

    with pytest.raises(ValueError, match="Unsupported physics_backend"):
        compat.read_joint_position_limits(articulation, backend="bullet")


def test_reader_accepts_string_backed_backend_enum():
    from enum import Enum

    class Backend(str, Enum):
        PHYSX = "physx"

    expected = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    articulation = _articulation(root_view=SimpleNamespace(get_dof_limits=lambda: expected))

    assert compat.read_joint_position_limits(articulation, backend=Backend.PHYSX) is expected
