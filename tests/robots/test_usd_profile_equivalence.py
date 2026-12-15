"""Real fabric USDs preserve the public robot model supplied by the URDFs."""

import copy
import os

import numpy as np
import pytest
import torch
import yaml
from fabrics_sim.prod.kinematics import Kinematics
from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotKinematics
from fabrics_sim.utils.path_utils import get_robot_config_path, get_robot_usd_path
from fabrics_sim.utils.rotation_utils import quaternion_to_matrix

from dextrah.robots.base import (
    RobotProfile,
    RobotProfileCfg,
    _parse_usd_joints,
    _usd_kinematics_model,
    create_action_layout,
)
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from dextrah.robots.rizon_sharpa import RIZON_SHARPA_PROFILE_CFG

# USD stores degree limits and float32 transforms; URDF uses decimal radians.
LIMIT_ATOL_RAD = 2e-7
FK_POS_ATOL_M = 2e-6
FK_ROT_ATOL = 3e-6
NUM_POSES = 8
pytestmark = pytest.mark.asset_trees(
    KUKA_ALLEGRO_PROFILE_CFG.asset_tree, RIZON_SHARPA_PROFILE_CFG.asset_tree
)


def profile_pair(cfg: RobotProfileCfg) -> tuple[RobotProfile, RobotProfile]:
    usd = RobotProfile(cfg)
    urdf = RobotProfile(cfg.replace(usd_dir=None, usd_model=None))
    urdf.load_urdf()
    return usd, urdf


def joint_samples(profile: RobotProfile, count: int = NUM_POSES) -> torch.Tensor:
    lower, upper = torch.tensor(profile.joint_position_limits, dtype=torch.float32)
    generator = torch.Generator().manual_seed(215)
    return lower + (upper - lower) * torch.rand(count, profile.num_joints, generator=generator)


@pytest.fixture(
    params=[KUKA_ALLEGRO_PROFILE_CFG, RIZON_SHARPA_PROFILE_CFG],
    ids=["kuka_allegro", "rizon_sharpa"],
)
def profiles(request: pytest.FixtureRequest) -> tuple[RobotProfile, RobotProfile]:
    return profile_pair(request.param)


def test_profile_usd_is_the_fabric_model(profiles: tuple[RobotProfile, RobotProfile]) -> None:
    """The fabric built for this robot (robot config ``<profile name>.yaml``) parses the profile's USD."""
    usd, _ = profiles
    with open(get_robot_config_path(f"{usd.cfg.name}.yaml")) as f:
        robot = yaml.safe_load(f)["robot"]
    assert (robot["robot_dir_name"], robot["robot_name"], robot["kinematics_source"]) == (
        usd.cfg.usd_dir,
        usd.cfg.usd_model,
        "usd",
    )


def test_usd_limits_and_joint_order_match_urdf(profiles: tuple[RobotProfile, RobotProfile]) -> None:
    usd, urdf = profiles
    assert usd.cfg.usd_model is not None
    assert usd.urdf is None  # USD limits must work without loading the URDF model.
    kin, permutation = usd.get_kinematics(NUM_POSES, "cpu")
    names = usd.cfg.joint_names
    assert names == urdf.cfg.joint_names
    assert set(kin.urdf_info.cspace_names) == set(names)
    assert set(names) == {j.name for j in urdf.urdf.actuated_joints}
    if permutation is None:
        assert list(kin.urdf_info.cspace_names) == names
    else:
        assert [names[i] for i in permutation.tolist()] == list(kin.urdf_info.cspace_names)
    np.testing.assert_allclose(
        usd.joint_position_limits, urdf.joint_position_limits, atol=LIMIT_ATOL_RAD, rtol=0
    )
    usd_cspace, urdf_cspace = profile_pair(usd.cfg.replace(action_mode="cspace"))
    usd_layout = create_action_layout(usd_cspace)
    urdf_layout = create_action_layout(urdf_cspace)
    for actual, expected in zip(usd_layout.arm_layouts, urdf_layout.arm_layouts, strict=True):
        np.testing.assert_allclose(
            actual.arm_limits, expected.arm_limits, atol=LIMIT_ATOL_RAD, rtol=0
        )
        np.testing.assert_allclose(
            actual.hand_limits, expected.hand_limits, atol=LIMIT_ATOL_RAD, rtol=0
        )


def test_warm_usd_parse_is_shared_and_each_profile_checks_its_own_joints(
    profiles: tuple[RobotProfile, RobotProfile],
) -> None:
    usd, _ = profiles
    usd.load_model()
    lower, upper = usd.joint_position_limits
    lower[0] = upper[0] = float("nan")  # the caller's lists, not the cached parse
    parses = _parse_usd_joints.cache_info().misses

    names = list(usd.cfg.joint_names)
    reordered = RobotProfile(usd.cfg.replace(joint_names=names[::-1]))
    reordered.load_model()
    expected = [list(reversed(side)) for side in RobotProfile(usd.cfg).joint_position_limits]
    assert [list(side) for side in reordered.joint_position_limits] == expected
    assert not np.isnan(expected).any()
    for joint_names, match in [
        (names[:-1], "not in the profile"),
        (names[:-1] + ["no_such_joint"], "missing from the USD"),
        (names + names[:1], "duplicates"),
    ]:
        refused = RobotProfile(usd.cfg.replace(joint_names=joint_names))
        with pytest.raises(ValueError, match=match):
            refused.load_model()
        with pytest.raises(ValueError, match=match):
            _ = refused.joint_position_limits
    assert _parse_usd_joints.cache_info().misses == parses


def test_usd_parse_is_keyed_by_the_absolute_path(
    profiles: tuple[RobotProfile, RobotProfile], monkeypatch: pytest.MonkeyPatch
) -> None:
    import fabrics_sim.utils.path_utils as path_utils

    usd, _ = profiles
    limits = usd.joint_position_limits
    parses = _parse_usd_joints.cache_info().misses
    real = path_utils.get_robot_usd_path(usd.cfg.asset_tree, usd.cfg.usd_dir, usd.cfg.usd_model)
    relative = os.path.relpath(real)
    monkeypatch.setattr(path_utils, "get_robot_usd_path", lambda *_: relative)
    assert RobotProfile(usd.cfg).joint_position_limits == limits
    assert _parse_usd_joints.cache_info().misses == parses


def test_profiles_share_the_usd_parse_but_not_the_fk_workspace(
    profiles: tuple[RobotProfile, RobotProfile],
) -> None:
    usd, _ = profiles
    first, permutation = usd.get_kinematics(NUM_POSES, "cpu")
    parses = _usd_kinematics_model.cache_info().misses
    second, _ = RobotProfile(usd.cfg).get_kinematics(NUM_POSES, "cpu")
    assert _usd_kinematics_model.cache_info().misses == parses
    assert second is not first and second.model is first.model

    q = joint_samples(usd)
    model_q = q if permutation is None else q.index_select(1, permutation)
    first_out = RobotKinematics.apply(torch.zeros_like(model_q), first)[0].clone()
    path = get_robot_usd_path(usd.cfg.asset_tree, usd.cfg.usd_dir, usd.cfg.usd_model)
    fresh = Kinematics(path, NUM_POSES, thread_across_links=False, device="cpu")
    expected = RobotKinematics.apply(model_q, fresh)[0].clone()
    assert torch.equal(RobotKinematics.apply(model_q, second)[0], expected)
    assert not torch.equal(first_out, expected)
    assert torch.equal(first.batch_link_transforms_torch.detach(), first_out)


def metadata_containers(kin: Kinematics) -> dict[str, dict | list]:
    """Every dict and list a kinematics object exposes, on itself and on its ``urdf_info``."""
    found = {name: value for name, value in vars(kin).items() if isinstance(value, (dict, list))}
    for name, value in vars(kin.urdf_info).items():
        if isinstance(value, (dict, list)):
            found[f"urdf_info.{name}"] = value
    return found


def test_profiles_own_their_kinematics_metadata(
    profiles: tuple[RobotProfile, RobotProfile],
) -> None:
    """Mutating one profile's kinematics metadata reaches neither a live nor a later profile."""
    usd, _ = profiles
    first, _ = usd.get_kinematics(NUM_POSES, "cpu")
    second, _ = RobotProfile(usd.cfg).get_kinematics(NUM_POSES, "cpu")
    expected = copy.deepcopy(metadata_containers(second))
    assert expected.keys() >= {"urdf_info.cspace_names", "link_index_map", "link_names"}
    for value in metadata_containers(first).values():
        if isinstance(value, list):
            value.append("mutation_probe")
        else:
            value["mutation_probe"] = None
    assert metadata_containers(second) == expected
    third, _ = RobotProfile(usd.cfg).get_kinematics(NUM_POSES, "cpu")
    assert metadata_containers(third) == expected


def weighted_fk(
    kin: Kinematics, model_q: torch.Tensor, weights: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Leaf joint positions and a weighted sum of their FK transforms and Jacobians."""
    leaf = model_q.clone().requires_grad_()
    transforms, jacobians = RobotKinematics.apply(leaf, kin)
    return leaf, (transforms * weights[0]).sum() + (jacobians * weights[1]).sum()


def test_interleaved_profiles_backpropagate_like_uncached_kinematics(
    profiles: tuple[RobotProfile, RobotProfile],
) -> None:
    """Two profiles' forwards before either backward give each its uncached gradient."""
    usd, _ = profiles
    q = joint_samples(usd)
    generator = torch.Generator().manual_seed(459)
    cases = []
    for profile, rows in ((usd, q), (RobotProfile(usd.cfg), q.flip(0))):
        kin, permutation = profile.get_kinematics(NUM_POSES, "cpu")
        model_q = rows if permutation is None else rows.index_select(1, permutation)
        weights = (
            torch.randn(NUM_POSES, kin.num_links, 7, generator=generator),
            torch.randn(NUM_POSES, kin.num_links, kin.cspace_dim, 3, generator=generator),
        )
        cases.append((kin, model_q, weights))
    forwards = [weighted_fk(*case) for case in cases]
    for _, loss in forwards:
        loss.backward()
    path = get_robot_usd_path(usd.cfg.asset_tree, usd.cfg.usd_dir, usd.cfg.usd_model)
    for (leaf, _), (_, model_q, weights) in zip(forwards, cases, strict=True):
        fresh = Kinematics(path, NUM_POSES, thread_across_links=False, device="cpu")
        expected, loss = weighted_fk(fresh, model_q, weights)
        loss.backward()
        assert expected.grad.any()
        assert torch.equal(leaf.grad, expected.grad)


def test_usd_named_bodies_match_urchin_fk(profiles: tuple[RobotProfile, RobotProfile]) -> None:
    usd, urdf = profiles
    q = joint_samples(urdf)
    kin, permutation = usd.get_kinematics(NUM_POSES, "cpu")
    model_q = q if permutation is None else q.index_select(1, permutation)
    transforms, _ = RobotKinematics.apply(model_q, kin)
    body_names: set[str] = set()
    for arm in usd.cfg.arm_configs:
        body_names.update(arm.all_fk_body_names)
        if arm.pose_frame is not None:
            body_names.add(arm.pose_frame)
    assert body_names <= set(kin.link_names)
    assert body_names <= set(urdf.urdf.link_map)
    names = sorted(body_names)
    indices = [kin.get_link_index(name) for name in names]
    actual = transforms[:, indices].detach()
    rotations = quaternion_to_matrix(actual[..., [6, 3, 4, 5]].reshape(-1, 4))
    rotations = rotations.reshape(NUM_POSES, len(names), 3, 3)
    for sample, positions, rotation in zip(q.tolist(), actual[..., :3], rotations, strict=True):
        oracle = urdf.urdf.link_fk(cfg=dict(zip(urdf.cfg.joint_names, sample, strict=True)))
        by_name = {link.name: transform for link, transform in oracle.items()}
        expected = np.stack([by_name[name] for name in names])
        np.testing.assert_allclose(
            positions.numpy(), expected[:, :3, 3], atol=FK_POS_ATOL_M, rtol=0
        )
        np.testing.assert_allclose(rotation.numpy(), expected[:, :3, :3], atol=FK_ROT_ATOL, rtol=0)
