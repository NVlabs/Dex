"""Scene writes and reads must not depend on IsaacLab's deprecated bridges."""

import inspect
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from dextrah.nodes.scene.articulation import ArticulationSourceNode
from dextrah.nodes.scene.primitive_object import IsaacPrimitiveObject, PrimitiveObjectSourceNode


class _ExplicitArray:
    """Only the non-deprecated Torch accessor is available."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.torch = tensor


class _TargetCommand:
    def __init__(self) -> None:
        self.position = torch.full((3, 4), -9.0)
        self.velocity = torch.full((3, 4), -8.0)

    def set_position_index(self, *, value: torch.Tensor, joint_ids: torch.Tensor) -> None:
        self.position[:, joint_ids] = value

    def set_velocity_index(self, *, value: torch.Tensor, joint_ids: torch.Tensor) -> None:
        self.velocity[:, joint_ids] = value


@pytest.mark.parametrize("velocity", [False, True])
def test_program_targets_preserve_order_and_uncommanded_joints(velocity: bool) -> None:
    commands = _TargetCommand()
    node = SimpleNamespace(
        _robot=SimpleNamespace(actuators=SimpleNamespace(target_command=commands)),
        _actuated_ids=torch.tensor([3, 1], dtype=torch.int32),
    )
    q = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    qd = q + 20 if velocity else None
    ArticulationSourceNode._write_joint_targets(node, q, qd)
    torch.testing.assert_close(commands.position[:, [3, 1]], q)
    torch.testing.assert_close(commands.position[:, [0, 2]], torch.full((3, 2), -9.0))
    expected_velocity = torch.full((3, 4), -8.0)
    if velocity:
        expected_velocity[:, [3, 1]] = qd
    torch.testing.assert_close(commands.velocity, expected_velocity)


class _RigidObject:
    def __init__(self) -> None:
        self.num_instances = 3
        self.num_bodies = 1
        self.position = torch.full((3, 3), -5.0)
        self.quaternion = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(3, 1)
        self.velocity = torch.full((3, 6), 7.0)
        self.com_offset = torch.tensor([0.1, -0.2, 0.3])
        self.com_position = self.position + self.com_offset
        self.data = SimpleNamespace(
            root_pos_w=_ExplicitArray(self.position),
            root_quat_w=_ExplicitArray(self.quaternion),
            root_vel_w=_ExplicitArray(self.velocity),
        )
        self.root_view = SimpleNamespace(
            get_masses=lambda: wp.array([[1.0], [2.0], [3.0]], dtype=float, device="cpu")
        )

    def write_root_link_pose_to_sim_index(
        self, *, root_pose: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        from isaaclab.utils.math import quat_apply

        self.position[env_ids] = root_pose[:, :3]
        self.quaternion[env_ids] = root_pose[:, 3:]
        self.com_position[env_ids] = root_pose[:, :3] + quat_apply(
            root_pose[:, 3:], self.com_offset.expand(len(env_ids), -1)
        )

    def write_root_com_velocity_to_sim_index(
        self, *, root_velocity: torch.Tensor, env_ids: torch.Tensor
    ) -> None:
        self.velocity[env_ids] = root_velocity


@pytest.fixture
def explicit_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    import isaaclab.utils.warp as warp_utils

    monkeypatch.setattr(warp_utils, "ProxyArray", _ExplicitArray)


def _primitive_node() -> SimpleNamespace:
    obj = _RigidObject()
    origins = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    state = {
        "object_root_pos": obj.position.clone(),
        "object_root_quat": obj.quaternion.clone(),
        "object_root_vel": obj.velocity.clone(),
        "object_mass": torch.ones(3, 1),
    }

    class Store(dict):
        pass

    store = Store(
        {
            "adr/object_spawn/x_width_spawn": torch.tensor(0.2),
            "adr/object_spawn/y_width_spawn": torch.tensor(0.4),
            "adr/object_spawn/rotation": torch.tensor(0.0),
        }
    )
    store.state = state
    return SimpleNamespace(
        _ensure_setup=lambda: None,
        _object=obj,
        _physics_backend="physx",
        _backend=IsaacPrimitiveObject(),
        _reset_state=torch.zeros(3, 13),
        env=SimpleNamespace(
            num_envs=3,
            device="cpu",
            scene=SimpleNamespace(env_origins=origins),
            table=SimpleNamespace(
                data=SimpleNamespace(
                    root_pos_w=_ExplicitArray(origins + torch.tensor([0.0, 0.0, 0.5]))
                )
            ),
        ),
        tensors=store,
        cfg=SimpleNamespace(use_fmb_peg_object=False),
        spawn_x_width=store["adr/object_spawn/x_width_spawn"],
        spawn_y_width=store["adr/object_spawn/y_width_spawn"],
        spawn_rotation=store["adr/object_spawn/rotation"],
        _x_center=-0.55,
        _y_center=torch.tensor([0.1, 0.2, 0.3]),
        _height_above_table=0.15,
        _height_above_table_range=None,
        _x_unit_tensor=torch.tensor([[1.0, 0.0, 0.0]]).repeat(3, 1),
        _y_unit_tensor=torch.tensor([[0.0, 1.0, 0.0]]).repeat(3, 1),
        object_root_pos=state["object_root_pos"],
        object_root_quat=state["object_root_quat"],
        object_root_vel=state["object_root_vel"],
        object_mass=state["object_mass"],
    )


@pytest.mark.parametrize("partial", [False, True])
def test_primitive_reset_preserves_rng_frames_and_selection(
    explicit_arrays: None, partial: bool
) -> None:
    node = _primitive_node()
    ids = torch.tensor([2, 0]) if partial else torch.arange(3)
    torch.manual_seed(47)
    xy = torch.rand(len(ids), 2) - 0.5
    expected = node.env.scene.env_origins[ids].clone()
    expected[:, 0] += xy[:, 0] * 0.2 - 0.55
    expected[:, 1] += xy[:, 1] * 0.4 + node._y_center[ids]
    expected[:, 2] += 0.65
    torch.rand(len(ids), 2)  # The zero-width rotation still consumes the same draw.
    expected_rng = torch.get_rng_state()
    torch.manual_seed(47)
    # Exercise the scene implementation, not the engine's stage dispatcher.
    inspect.unwrap(PrimitiveObjectSourceNode.reset)(node, ids if partial else None)
    torch.testing.assert_close(node._object.position[ids], expected)
    torch.testing.assert_close(node._object.com_position[ids], expected + node._object.com_offset)
    torch.testing.assert_close(node._object.velocity[ids], torch.zeros(len(ids), 6))
    torch.testing.assert_close(node.object_root_pos[ids], expected)
    torch.testing.assert_close(node.object_root_quat[ids], node._object.quaternion[ids])
    torch.testing.assert_close(node.object_root_vel[ids], torch.zeros(len(ids), 6))
    torch.testing.assert_close(node.object_mass[ids, 0], ids.float() + 1)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    if partial:
        torch.testing.assert_close(node._object.position[1], torch.full((3,), -5.0))
        torch.testing.assert_close(node._object.velocity[1], torch.full((6,), 7.0))
        torch.testing.assert_close(node.object_root_pos[1], torch.full((3,), -5.0))


@pytest.mark.parametrize("quat_ordering", ["xyzw", "wxyz"])
def test_object_transform_reads_pose_without_deprecated_combined_state(
    explicit_arrays: None, quat_ordering: str
) -> None:
    from dextrah.geometry.object_meshes import get_object_transforms

    pose = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.6, 0.8]])
    obj = SimpleNamespace(data=SimpleNamespace(root_link_pose_w=_ExplicitArray(pose)))
    original = pose.clone()
    result = get_object_transforms(obj, torch.tensor([[0.1, 0.2, 0.3]]), 0.4, quat_ordering)
    expected = torch.tensor([[0.9, 1.8, 2.3, 0.0, 0.0, 0.6, 0.8]])
    if quat_ordering == "wxyz":
        expected[:, 3:] = expected[:, 3:].roll(1, dims=-1)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(pose, original)
