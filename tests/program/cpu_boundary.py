"""CPU stand-ins for simulator I/O and the CUDA-only fabric adapter.

The engine, hooks, progressive nodes, rewards, observations and CPU-capable
privileged nodes stay real. Cases supply simulator outputs through graph pins.
This checks wiring and lifecycle, not the simulator or fabric's numerical parity.
"""

from functools import partial

import pytest
import torch
from dex_tensors.engine import Program

from dextrah.nodes.clutter import TargetMeshDistanceNode
from dextrah.nodes.contact import ContactSensorSourceNode
from dextrah.nodes.fabric import FabricNode
from dextrah.nodes.fixture import FixtureSourceNode
from dextrah.nodes.gripper import FingerContactSourceNode
from dextrah.nodes.mesh_distance import MeshDistanceSourceNode
from dextrah.nodes.reposing import GravityAnnealNode
from dextrah.nodes.scene.adr_stepper import ADRStepperNode
from dextrah.nodes.scene.articulation import ArticulationSourceNode
from dextrah.nodes.scene.camera import CameraSourceNode
from dextrah.nodes.scene.clutter_objects import ClutterObjectSourceNode
from dextrah.nodes.scene.contact_sensor import (
    # Scene contact sensing is distinct from nodes/contact.py's source.
    ContactSensorSourceNode as SceneContactSensorSourceNode,
)
from dextrah.nodes.scene.foveated_camera import FoveatedCameraSourceNode
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNode
from dextrah.nodes.scene.primitive_object import PrimitiveObjectSourceNode
from dextrah.nodes.scene.table import TableSourceNode
from dextrah.nodes.scene.visual_randomization import VisualRandomizationNode
from dextrah.nodes.scene.world import GroundPlaneNode, LightingNode
from dextrah.nodes.tactile import SharpaTactileSourceNode
from dextrah.tasks.observations.geometry import MeshPointDistanceNode

SIMULATOR_SOURCES = (
    ADRStepperNode,
    ArticulationSourceNode,
    CameraSourceNode,
    ContactSensorSourceNode,
    FingerContactSourceNode,
    FixtureSourceNode,
    FoveatedCameraSourceNode,
    GroundPlaneNode,
    ClutterObjectSourceNode,
    LightingNode,
    MeshDistanceSourceNode,
    MeshObjectSourceNode,
    PrimitiveObjectSourceNode,
    SceneContactSensorSourceNode,
    SharpaTactileSourceNode,
    TableSourceNode,
    VisualRandomizationNode,
)
REFRESHED_SOURCES = (
    ArticulationSourceNode,
    CameraSourceNode,
    ContactSensorSourceNode,
    FingerContactSourceNode,
    FixtureSourceNode,
    FoveatedCameraSourceNode,
    ClutterObjectSourceNode,
    MeshDistanceSourceNode,
    MeshObjectSourceNode,
    PrimitiveObjectSourceNode,
    SceneContactSensorSourceNode,
    SharpaTactileSourceNode,
)


class _CPUFabricAdapter:
    """Small deterministic integrator; FabricNode still owns reset/step/state."""

    def __init__(self, node: FabricNode) -> None:
        self.dt = node.cfg.dt
        self.qdd = torch.zeros(node.info.num_envs, node.profile.num_joints, device=node.info.device)
        self.default_arm_speed_scale = 1.0
        self.default_hand_speed_scale = 1.0
        self.default_damping_gain: torch.Tensor

    def reset(self, seed: torch.Tensor, env_ids: torch.Tensor | slice) -> None:
        self.qdd[env_ids] = 0.0

    def __call__(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        arm_targets: list[torch.Tensor],
        hand_targets: list[torch.Tensor],
        *,
        arm_home_targets: list[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        velocity = torch.cat(arm_targets + hand_targets, dim=-1).mean(dim=-1, keepdim=True)
        velocity = velocity.expand_as(q).clone()
        self.qdd = (velocity - qd) / self.dt
        return q + self.dt * velocity, velocity


def _reset_simulator(env_ids: torch.Tensor | None = None) -> None:
    pass


def _refresh_simulator() -> None:
    pass


def _set_joint_targets(q: torch.Tensor, qd: torch.Tensor | None = None) -> None:
    pass


def _apply_wrench(forces: torch.Tensor, torques: torch.Tensor) -> None:
    pass


def _set_gravity() -> None:
    pass


def _query_surface(query_points: torch.Tensor, transforms: torch.Tensor) -> torch.Tensor:
    # A sphere at the supplied object pose replaces the USD mesh query interface.
    return (query_points - transforms[:, :, :3]).norm(dim=-1).sub(0.05).clamp_min(0.0)


class _SphereTargetMeshQuery:
    """The clutter's ``TargetMeshQuery`` without a stage: every slot holds the same sphere,
    queried at the pose the node hands over, which is its target's."""

    def mesh_ids(self, node: TargetMeshDistanceNode) -> torch.Tensor:
        shape = (node.info.num_envs, node.object_source.cfg.num_objects)
        return torch.zeros(shape, dtype=torch.int64, device=node.info.device)

    def query(
        self,
        node: TargetMeshDistanceNode,
        query_points: torch.Tensor,
        mesh_ids: torch.Tensor,
        transforms: torch.Tensor,
    ) -> torch.Tensor:
        return _query_surface(query_points, transforms)


def _set_gaze(gaze_angles_deg: torch.Tensor) -> None:
    pass


def apply_cpu_boundary(
    program: Program, monkeypatch: pytest.MonkeyPatch, *, real: tuple[type, ...] = ()
) -> None:
    """Replace simulator seams on this build; retain every progressive stage. A node of a
    class in ``real`` keeps every seam: it runs on its own CPU stand-in (the articulation
    on its recorder, ``test_scene_nodes_reset``), so its outputs are not pinned either."""
    for node in program.graph.nodes.values():
        if isinstance(node, real):
            continue
        if isinstance(node, SIMULATOR_SOURCES):
            monkeypatch.setattr(node, "reset", _reset_simulator)
        if isinstance(node, REFRESHED_SOURCES):
            monkeypatch.setattr(node, "refresh", _refresh_simulator)
        if isinstance(node, ArticulationSourceNode):
            monkeypatch.setattr(node, "set_joint_targets", _set_joint_targets)
        if isinstance(node, GravityAnnealNode):
            # Its scalar reset is device math; only the PhysX write is a simulator seam.
            monkeypatch.setattr(node, "set_gravity", _set_gravity)
        if isinstance(
            node,
            (PrimitiveObjectSourceNode, MeshObjectSourceNode, ClutterObjectSourceNode),
        ):
            monkeypatch.setattr(node, "apply_wrench", _apply_wrench)
        if isinstance(node, FoveatedCameraSourceNode):
            monkeypatch.setattr(node, "set_gaze", _set_gaze)
        if isinstance(node, TargetMeshDistanceNode):
            # The builder hands the node no ``sim_io``, so the stand-in takes the place of
            # the one it resolved: the node's own target selection runs on it.
            monkeypatch.setattr(node, "_sim_io", _SphereTargetMeshQuery())
        if isinstance(node, MeshPointDistanceNode):
            monkeypatch.setattr(node, "_query", _query_surface)
        if isinstance(node, FabricNode):
            monkeypatch.setattr(node, "_create_fabric", partial(_CPUFabricAdapter, node))


def simulator_input_keys(program: Program) -> set[str]:
    """Declared simulator dependencies, including reset-only and direct hook reads.

    Call after the dry cycle so direct observation/auxiliary reads are recorded.
    Static wiring also covers inputs consumed only when constructing the real
    fabric adapter, such as table transforms.
    """
    graph = program.graph
    nodes = graph.nodes
    reads = set().union(*(graph.reads(name) for name in nodes))
    reads.update(set().union(*graph.entry_reads().values()))
    return {
        key
        for key in reads
        if "." in key and isinstance(nodes[key.rpartition(".")[0]], SIMULATOR_SOURCES)
    }
