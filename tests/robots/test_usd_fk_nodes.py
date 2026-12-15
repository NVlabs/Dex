"""Each FK consumer preserves RS poses and velocities across the USD migration."""

import pytest
import torch
from dex_tensors.engine import build, external
from fabrics_sim.utils.rotation_utils import quaternion_to_matrix

from dextrah.nodes import kinematics as program
from dextrah.program.bases import Info
from dextrah.robots.base import RobotProfile
from dextrah.robots.rizon_sharpa import RIZON_SHARPA_PROFILE_CFG
from tests.robots.test_usd_profile_equivalence import NUM_POSES, joint_samples, profile_pair

# Single-precision FK/Jacobian accumulation, including nonzero anchor offsets.
NODE_ATOL = 1e-5
pytestmark = pytest.mark.asset_trees(RIZON_SHARPA_PROFILE_CFG.asset_tree)


def _assert_outputs_equal(
    actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]
) -> None:
    assert actual.keys() == expected.keys()
    for name, reference in expected.items():
        value = actual[name]
        if name in {"quat", "arm_0_quat"}:
            # USD and URDF can choose opposite signs for the same unit quaternion.
            value = value.reshape(-1, 4)
            reference = reference.reshape(-1, 4)
            torch.testing.assert_close(
                value.norm(dim=-1), torch.ones(value.shape[0]), atol=NODE_ATOL, rtol=0
            )
            value = quaternion_to_matrix(value[:, [3, 0, 1, 2]])
            reference = quaternion_to_matrix(reference[:, [3, 0, 1, 2]])
        torch.testing.assert_close(
            value, reference, atol=NODE_ATOL, rtol=0, msg=lambda message: f"{name}: {message}"
        )


@pytest.fixture
def profiles() -> tuple[RobotProfile, RobotProfile]:
    return profile_pair(RIZON_SHARPA_PROFILE_CFG.replace(action_mode="cspace"))


def _inputs(profile: RobotProfile) -> tuple[torch.Tensor, torch.Tensor]:
    q = joint_samples(profile)
    generator = torch.Generator().manual_seed(516)
    qd = torch.randn(q.shape, generator=generator)
    return q, qd


def _program_outputs(
    kind: str, profile: RobotProfile, q: torch.Tensor, qd: torch.Tensor
) -> dict[str, torch.Tensor]:
    arm = profile.cfg.arm_configs[0]
    names = tuple(arm.fk_body_names["primary"])
    with build("fk", profile=profile, info=Info(NUM_POSES, "cpu")):
        joint_pos = external("q", shape=q.shape)
        joint_vel = external("qd", shape=qd.shape)
        # Palm consumers receive external positions, so the runtime FK node cannot
        # accidentally supply their orientation or hide a missed permutation.
        fk_pos = external("fk_pos", shape=(NUM_POSES, len(names) * 3))
        target = external("target", shape=(NUM_POSES, arm.num_arm_joints))
        if kind == "runtime":
            node = program.FKRuntimeNodeCfg(
                include_all_bodies=True, include_orientation=True, point_offsets=()
            ).make(joint_pos=joint_pos, joint_vel=joint_vel)
            outputs = ["arm_0_pos", "arm_0_vel", "arm_0_all_pos", "arm_0_quat"]
        elif kind == "nominal":
            node = program.FKNominalNodeCfg().make(home_joint_pos=joint_pos)
            outputs = ["arm_0_nominal_pos"]
        elif kind == "body":
            node = program.FKBodyPoseNodeCfg(link_names=tuple(arm.all_fk_body_names)).make(
                joint_pos=joint_pos
            )
            outputs = ["pos", "quat"]
        elif kind == "palm_commanded":
            node = program.PalmPoseNodeCfg(palm_index=len(names) - 1).make(
                fk_pos=fk_pos, arm_target=target
            )
            outputs = ["palm_pose"]
        elif kind == "palm_measured":
            node = program.PalmPoseFromFKNodeCfg(
                palm_index=len(names) - 1, control_frame=arm.pose_frame
            ).make(fk_pos=fk_pos, joint_pos=joint_pos)
            outputs = ["palm_pose"]
        else:
            raise ValueError(kind)
    joint_pos.set(q)
    joint_vel.set(qd)
    fk_pos.set(
        torch.arange(NUM_POSES * len(names) * 3, dtype=torch.float32).reshape(
            NUM_POSES, len(names) * 3
        )
        / 100
    )
    target.set(q[:, arm.arm_joint_slice].contiguous())
    return {name: getattr(node, name).clone() for name in outputs}


@pytest.mark.parametrize("kind", ["runtime", "nominal", "body", "palm_commanded", "palm_measured"])
def test_program_fk_consumers(kind: str, profiles: tuple[RobotProfile, RobotProfile]) -> None:
    usd, urdf = profiles
    q, qd = _inputs(urdf)
    expected = _program_outputs(kind, urdf, q, qd)
    actual = _program_outputs(kind, usd, q, qd)
    _assert_outputs_equal(actual, expected)


@pytest.mark.parametrize("kind", ["palm_commanded", "palm_measured"])
def test_palm_consumers_respect_public_arm_order(
    kind: str, profiles: tuple[RobotProfile, RobotProfile]
) -> None:
    usd, urdf = profiles
    q, qd = _inputs(urdf)
    # The shipped RS permutation only moves fingers, downstream of the palm.
    # Reorder the public arm joints too so omitting either palm permutation fails.
    arm_count = usd.cfg.arm_configs[0].num_arm_joints
    order = list(reversed(range(arm_count))) + list(range(arm_count, usd.num_joints))
    reordered = RobotProfile(usd.cfg.replace(joint_names=[usd.cfg.joint_names[i] for i in order]))
    expected = _program_outputs(kind, urdf, q, qd)
    actual = _program_outputs(kind, reordered, q[:, order], qd[:, order])
    _assert_outputs_equal(actual, expected)
