"""CPU FK, joint-convention and static hand-clearance checks; no Kit renderer."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from fabrics_sim.utils.path_utils import get_robot_urdf_path
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from urchin import URDF  # urchin is the maintained urdfpy fork

from dextrah.assets.kuka_allegro.kuka_allegro import KUKA_ALLEGRO_USD_TREE
from dextrah.assets.tree_paths import tree_file
from dextrah.robots.kuka_allegro import constants as C
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG

pytestmark = pytest.mark.asset_trees(KUKA_ALLEGRO_PROFILE_CFG.asset_tree)

FINGERS = ("index", "middle", "ring", "thumb")
POSTURES = tuple(C.HAND_POSTURE_Q)


@pytest.fixture
def robot() -> URDF:
    return URDF.load(
        get_robot_urdf_path(KUKA_ALLEGRO_PROFILE_CFG.asset_tree, "kuka_allegro", "kuka_allegro")
    )


def _palm_fk(robot: URDF, hand_q: list[float]) -> dict[str, np.ndarray]:
    cfg = dict(zip(C.JOINT_NAMES, C.HOME_POSITION[:7] + hand_q, strict=True))
    world = {link.name: pose for link, pose in robot.link_fk(cfg=cfg).items()}
    palm_inverse = np.linalg.inv(world["palm_link"])
    return {name: palm_inverse @ pose for name, pose in world.items()}


@pytest.mark.parametrize("name", POSTURES)
def test_posture_limits_fk_and_active_mean(robot: URDF, name: str) -> None:
    q = C.HAND_POSTURE_Q[name]
    assert isinstance(q, list) and len(q) == 16
    # Same joint set as the URDF; the ORDER of actuated_joints is a loader
    # artifact (urchin walks the kinematic tree, urdfpy kept file order) and
    # link_fk takes a name-keyed cfg, so order carries no meaning here.
    assert sorted(joint.name for joint in robot.actuated_joints) == sorted(C.JOINT_NAMES)
    for joint_name, angle in zip(C.HAND_JOINT_NAMES, q, strict=True):
        joint = robot.joint_map[joint_name]
        assert joint.limit.lower <= angle <= joint.limit.upper
    poses = _palm_fk(robot, q)
    tips = np.array([poses[f"{finger}_biotac_tip"][:3, 3] for finger in FINGERS])
    np.testing.assert_allclose(tips, C.HAND_POSTURE_FINGERTIPS_PALM[name], atol=1e-7)
    active = C.HAND_POSTURE_ACTIVE_FINGERS[name]
    np.testing.assert_allclose(
        tips[list(active)].mean(axis=0), C.HAND_POSTURE_REACH_POINT_PALM[name], atol=1e-7
    )
    if name == "claw":
        assert active == (0, 1, 2, 3)
        assert np.all(tips[:, 0] > 0.06)  # All four tips ahead of the palm.
        assert np.all(tips[:3, 0] < 0.16)  # Long fingers are partially flexed.
        assert np.all(tips[:, 2] > 0.04)
    elif name in ("thumb_out", "thumb_only_out"):
        assert active == (3,)
        assert q[12:] == [1.5, 0.0, 0.0, 0.0]  # Opposed base, straight thumb.
        assert tips[3, 2] > 0.14  # Thumb extends in +Z, not long-finger +X.
        for index in range(3):
            assert q[4 * index : 4 * index + 4] == [0.0, 1.2, 1.4, 1.2]
            assert tips[index, 0] < 0.01  # No relaxed-fist compromise needed.
    else:
        expected_active = {
            "pointer_out": (0,),
            "pointer_middle_out": (0, 1),
            "three_fingers_out": (0, 1, 2),
            "middle_out": (1,),
            "ring_out": (2,),
            "middle_ring_out": (1, 2),
        }[name]
        assert active == expected_active
        assert np.all(tips[list(active), 0] > 0.19)
        for index in set(range(3)) - set(active):
            assert tips[index, 0] < 0.01  # Folded tips return toward the palm.


def test_thumb_reach_and_push_have_equal_geometry_but_independent_targets() -> None:
    assert C.THUMB_ONLY_OUT_Q == C.THUMB_OUT_Q
    assert C.THUMB_ONLY_OUT_Q is not C.THUMB_OUT_Q
    assert C.HAND_POSTURE_Q["thumb_out"] is C.THUMB_OUT_Q
    assert C.HAND_POSTURE_Q["thumb_only_out"] is C.THUMB_ONLY_OUT_Q
    assert (
        C.HAND_POSTURE_FINGERTIPS_PALM["thumb_out"]
        == C.HAND_POSTURE_FINGERTIPS_PALM["thumb_only_out"]
    )
    assert (
        C.HAND_POSTURE_REACH_POINT_PALM["thumb_out"]
        == C.HAND_POSTURE_REACH_POINT_PALM["thumb_only_out"]
    )


def test_curled_target_values_are_not_aliased() -> None:
    assert C.CURLED_Q == [0.0] * 12 + [1.5, 0.60147215, 0.33795027, 0.60845138]
    assert C.THREE_FINGERS_OUT_Q == C.CURLED_Q
    assert C.THREE_FINGERS_OUT_Q is not C.CURLED_Q
    assert C.FK_BODY_NAMES["primary"][1:] == [f"{f}_biotac_tip" for f in FINGERS]


def _hand_hulls(robot: URDF, hand_q: list[float]) -> dict[str, np.ndarray]:
    poses = _palm_fk(robot, hand_q)
    names = ["palm_link"] + [f"{f}_link_{i}" for f in FINGERS for i in range(4)]
    equations = {}
    for name in names:
        mesh = robot.link_map[name].collision_mesh.convex_hull
        vertices = mesh.vertices @ poses[name][:3, :3].T + poses[name][:3, 3]
        equations[name] = ConvexHull(vertices).equations
    return equations


def _penetrating_pairs(robot: URDF, hand_q: list[float]) -> list[tuple[str, str]]:
    """Check all non-adjacent hand-link hulls, including same-finger pairs.

    Maximize the inscribed sphere radius in the intersection of two hulls.
    Positive radius means penetration; negative means separated. Adjacent
    links are excluded because their intentional joint overlap is not a
    self-contact pair. This is static geometry, not a dynamic contact test.
    """
    adjacent = {frozenset((joint.parent, joint.child)) for joint in robot.joints}
    hulls = _hand_hulls(robot, hand_q)
    hits = []
    for a, b in combinations(hulls, 2):
        if frozenset((a, b)) in adjacent:
            continue
        equations = np.concatenate((hulls[a], hulls[b]))
        result = linprog(
            [0, 0, 0, -1],
            A_ub=np.column_stack((equations[:, :3], np.ones(len(equations)))),
            b_ub=-equations[:, 3],
            bounds=[(None, None)] * 4,
            method="highs",
        )
        assert result.success, result.message
        if result.x[3] > 1e-7:
            hits.append((a, b))
    return hits


@pytest.mark.parametrize("name", POSTURES)
def test_no_nonadjacent_hand_hull_penetration(robot: URDF, name: str) -> None:
    assert _penetrating_pairs(robot, C.HAND_POSTURE_Q[name]) == []


def test_collision_check_rejects_thumb_folded_into_fist(robot: URDF) -> None:
    bad_q = C.POINTER_OUT_Q[:12] + [1.5, 0.6, 1.0, 1.0]
    assert ("middle_link_3", "thumb_link_3") in _penetrating_pairs(robot, bad_q)


def test_fabric_cpu_fk_matches_snapshots(
    robot: URDF, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    import warp as wp
    from fabrics_sim.prod.kinematics import Kinematics
    from fabrics_sim.taskmaps.robot_frame_origins_taskmap import RobotKinematics

    monkeypatch.setattr(wp.config, "kernel_cache_dir", str(tmp_path / "warp"))
    wp.init()
    kinematics = Kinematics(
        get_robot_urdf_path(KUKA_ALLEGRO_PROFILE_CFG.asset_tree, "kuka_allegro", "kuka_allegro"),
        len(POSTURES),
        device="cpu",
        thread_across_links=False,
    )
    for i, joint in enumerate(C.JOINT_NAMES):
        assert kinematics.get_cspace_index(joint) == i
    q = torch.tensor([C.HOME_POSITION[:7] + C.HAND_POSTURE_Q[name] for name in POSTURES])
    transforms, _ = RobotKinematics.apply(q, kinematics)
    palm_idx = kinematics.get_link_index("palm_link")
    tip_idx = [kinematics.get_link_index(f"{f}_biotac_tip") for f in FINGERS]
    for i, name in enumerate(POSTURES):
        palm = transforms[i, palm_idx].numpy()
        rotation = Rotation.from_quat(palm[3:]).as_matrix()
        tips = (transforms[i, tip_idx, :3].numpy() - palm[:3]) @ rotation
        np.testing.assert_allclose(tips, C.HAND_POSTURE_FINGERTIPS_PALM[name], atol=5e-7)


@pytest.mark.parametrize(
    "asset", ["kuka_allegro_colored.usd", "kuka_allegro_convexdecomp_fingertip_biotac.usd"]
)
@pytest.mark.asset_trees(KUKA_ALLEGRO_USD_TREE)
def test_usd_joint_conventions_and_hand_collision_geometry(robot: URDF, asset: str) -> None:
    # USD parsing needs pxr, but does not start Kit or require a GPU.
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial import cKDTree

    stage = Usd.Stage.Open(str(tree_file(KUKA_ALLEGRO_USD_TREE, asset)))
    joints = {
        prim.GetName(): UsdPhysics.RevoluteJoint(prim)
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.RevoluteJoint)
    }
    for name in C.HAND_JOINT_NAMES:
        usd_joint, urdf_joint = joints[name], robot.joint_map[name]
        assert usd_joint.GetBody0Rel().GetTargets()[0].name == urdf_joint.parent
        assert usd_joint.GetBody1Rel().GetTargets()[0].name == urdf_joint.child
        assert usd_joint.GetAxisAttr().Get() == "Z"
        np.testing.assert_allclose(urdf_joint.axis, [0, 0, 1])
        np.testing.assert_allclose(
            usd_joint.GetLocalPos0Attr().Get(), urdf_joint.origin[:3, 3], atol=1e-7
        )
        quat = usd_joint.GetLocalRot0Attr().Get()
        rotation = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
        np.testing.assert_allclose(rotation, urdf_joint.origin[:3, :3], atol=3e-7)
        np.testing.assert_allclose(usd_joint.GetLocalPos1Attr().Get(), [0, 0, 0], atol=1e-7)
        quat1 = usd_joint.GetLocalRot1Attr().Get()
        np.testing.assert_allclose(
            [*quat1.GetImaginary(), quat1.GetReal()], [0, 0, 0, 1], atol=1e-7
        )
        np.testing.assert_allclose(
            np.deg2rad([usd_joint.GetLowerLimitAttr().Get(), usd_joint.GetUpperLimitAttr().Get()]),
            [urdf_joint.limit.lower, urdf_joint.limit.upper],
            atol=1e-6,
        )

    # Validate that the meshes checked above really bound the USD collision
    # meshes, in each rigid body's own frame (including the decomposed asset).
    cache = UsdGeom.XformCache()
    for name in ["palm_link"] + [f"{f}_link_{i}" for f in FINGERS for i in range(4)]:
        body = stage.GetPrimAtPath(f"/kuka_allegro/{name}")
        inverse = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(body)).T)
        meshes = []
        for prim in Usd.PrimRange(body):
            if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh):
                local = inverse @ np.array(cache.GetLocalToWorldTransform(prim)).T
                points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                meshes.append(points @ local[:3, :3].T + local[:3, 3])
        assert meshes, name
        vertices = np.concatenate(meshes)
        urdf_vertices = robot.link_map[name].collision_mesh.vertices
        # Bidirectional vertex check catches geometry/scale/offset drift.
        assert cKDTree(urdf_vertices).query(vertices)[0].max() < 1e-6, name
        assert cKDTree(vertices).query(urdf_vertices)[0].max() < 1e-6, name
