# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

pytest.importorskip("isaaclab")


_MODULE_PATH = Path(__file__).parents[1] / "src/dextrah/geometry/env_relative_objects.py"


def _load_module() -> types.ModuleType:
    package_name = "stage_access_under_test"
    package = types.ModuleType(package_name)
    package.__path__ = []
    closest_points = types.ModuleType(f"{package_name}.closest_points")
    closest_points.query_closest_points = object()
    object_meshes = types.ModuleType(f"{package_name}.object_meshes")
    object_meshes.get_warp_mesh_geometry = object()
    object_meshes.get_object_transforms = object()

    sys.modules[package_name] = package
    sys.modules[closest_points.__name__] = closest_points
    sys.modules[object_meshes.__name__] = object_meshes
    spec = importlib.util.spec_from_file_location(
        f"{package_name}.env_relative_objects", _MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_env_relative_objects_uses_isaaclab_current_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_module()
    stage = object()
    monkeypatch.setattr(module, "get_current_stage", lambda: stage)

    objects = [object()]
    env_origins = torch.zeros((2, 3))
    instance = module.EnvRelativeObjects(
        objects=objects,
        prim_paths=[["/World/envs/env_0/object", "/World/envs/env_1/object"]],
        active_object_indices=torch.zeros(2, dtype=torch.int64),
        env_origins=env_origins,
        robot_height=0.0,
        device="cpu",
    )

    assert instance.stage is stage


def test_env_relative_objects_does_not_import_omni_usd() -> None:
    tree = ast.parse(_MODULE_PATH.read_text(encoding="utf-8"))

    imported_modules = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    imported_names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert "omni.usd" not in imported_modules | imported_names
    assert "isaaclab.sim.utils.stage" in imported_modules
