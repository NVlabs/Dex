"""The mesh object source's per-env mode on either side of the clone: after it on PhysX
(the plan never sees the prims), before it on Newton (each env's prim is the prototype of
its own world, with convex-hull colliders), with simulator writes replaced by CPU storage."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dextrah.nodes.scene import mesh_object
from dextrah.nodes.scene.mesh_object import (
    MESH_OBJECT_PRIM_TEMPLATE,
    MeshObjectSourceNode,
    MeshObjectSourceNodeCfg,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.mesh_colliders import AuthoredMeshHull
from tests.program.test_fixture_nodes import FakeRigidObject, N
from tests.program.test_mesh_spawn_frame import LIFT_CENTRE, PEG_PHYSICS, frame, mesh_graph

ENV_PRIMS = [MESH_OBJECT_PRIM_TEMPLATE.format(i) for i in range(N)]
LIFT_INPUTS = ("spawn_x_width", "spawn_y_width", "spawn_rotation")


def per_env_source(
    backend: PhysicsBackend, *, per_env: bool = True, physics: dict[str, float] | None = None
) -> MeshObjectSourceNode:
    """A one-mesh-library source on ``backend``: the lift centre, or ``physics`` with an
    explicit spawn frame."""
    setup = dict(
        objects_dir="objects",
        spawn_objects_per_env=per_env,
        renderer_type="rtx",
        newton_collider=AuthoredMeshHull(),
        object_scale_min=0.5,
        object_scale_max=1.1,
    )
    if physics is None:
        cfg = MeshObjectSourceNodeCfg(usd_subprim_path="", **setup, **LIFT_CENTRE)
    else:
        cfg = MeshObjectSourceNodeCfg(usd_subprim_path="", **setup, spawn_frame=frame(), **physics)
    _, node, _, _, env = mesh_graph(
        cfg, inputs=() if physics is not None else LIFT_INPUTS, table_from_env=physics is None
    )
    env.physics_backend = backend
    return node


def author_per_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, node: MeshObjectSourceNode
) -> list:
    """Run the node's scene setup with the stage writes captured: the per-env
    ``RigidObjectCfg`` of each authored prim, in env order."""
    import isaaclab.assets as assets

    asset_dir = tmp_path / "objects" / "USD" / "peg93"
    asset_dir.mkdir(parents=True, exist_ok=True)
    (asset_dir / "peg93.usd").touch()
    authored = []

    def rigid_object(cfg: assets.RigidObjectCfg) -> FakeRigidObject:
        if cfg.spawn is not None:
            authored.append(cfg)
        return FakeRigidObject()

    monkeypatch.setattr(mesh_object, "tree_file", lambda tree, relative: tmp_path / tree / relative)
    monkeypatch.setattr(node, "_ensure_env_wrapper_xform", lambda: None)
    monkeypatch.setattr(assets, "RigidObject", rigid_object)
    node.setup_scene()
    return authored


@pytest.mark.parametrize(
    ("backend", "post_clone"), [(PhysicsBackend.PHYSX, True), (PhysicsBackend.NEWTON, False)]
)
def test_per_env_mode_takes_its_side_of_the_clone_from_the_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, backend: PhysicsBackend, post_clone: bool
) -> None:
    """PhysX authors the per-env prims after cloning and gives the plan nothing; Newton
    authors them before it and routes env_K <- env_K's own prim."""
    node = per_env_source(backend)
    assert node.post_clone_setup is post_clone
    author_per_env(monkeypatch, tmp_path, node)
    if post_clone:
        assert node.clone_groups() == []
    else:
        assert node.clone_groups() == [(ENV_PRIMS, "/World/envs/env_{}/object/grasp_object")]


@pytest.mark.parametrize("backend", [PhysicsBackend.PHYSX, PhysicsBackend.NEWTON])
def test_clone_plan_mode_is_authored_before_cloning_on_every_backend(
    backend: PhysicsBackend,
) -> None:
    assert per_env_source(backend, per_env=False).post_clone_setup is False


@pytest.mark.parametrize("physics", [None, PEG_PHYSICS], ids=["frame_none", "peg_frame"])
def test_newton_per_env_prims_get_hull_colliders_and_physx_prims_do_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, physics: dict[str, float] | None
) -> None:
    """Every per-env prim is authored with its own scale on both backends; Newton's mesh
    colliders are convex hulls with the other collision settings kept, PhysX's spawn cfg
    carries the cfg's collision settings alone."""
    authored = {}
    for backend in PhysicsBackend:
        node = per_env_source(backend, physics=physics)
        authored[backend] = author_per_env(monkeypatch, tmp_path, node)
        assert [cfg.prim_path for cfg in authored[backend]] == ENV_PRIMS
        scales = torch.tensor([cfg.spawn.scale for cfg in authored[backend]])
        assert torch.unique(node.env.object_scale).numel() == N
        torch.testing.assert_close(scales, node.env.object_scale.expand(N, 3))
    for physx, newton in zip(
        authored[PhysicsBackend.PHYSX], authored[PhysicsBackend.NEWTON], strict=True
    ):
        hull = newton.spawn.collision_props.mesh_collision_property
        assert hull.mesh_approximation_name == "convexHull"
        if physics is None:
            assert physx.spawn.collision_props is None
        else:
            for spawn in (physx.spawn, newton.spawn):
                assert spawn.collision_props.contact_offset == physics["object_contact_offset"]
                assert spawn.collision_props.rest_offset == 0.0
            assert physx.spawn.collision_props.mesh_collision_property is None
        newton.spawn.collision_props = physx.spawn.collision_props
        assert newton == physx
