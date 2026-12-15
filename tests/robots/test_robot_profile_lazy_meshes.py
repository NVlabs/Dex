"""RobotProfile.load_urdf() defers mesh parsing to first access and otherwise matches an eager load.

Fixture: the Rizon-Sharpa URDF and the visual meshes of its TacMap finger bodies (the
elastomers). Regressions: joints, limits and
links equal an eager ``URDF.load``; no mesh is parsed at load; an accessed mesh equals the
eager one, so a consumer reading geometry after load sees the same values.
"""

import numpy as np
import pytest

from dextrah.robots.base import RobotProfile
from dextrah.robots.cell import active_hand
from dextrah.robots.rizon_sharpa.profile import RIZON_SHARPA_PROFILE_CFG

pytest.importorskip("fabrics_sim")
urchin = pytest.importorskip("urchin")
pytestmark = pytest.mark.asset_trees(RIZON_SHARPA_PROFILE_CFG.asset_tree)


def _mesh_geometries(urdf):
    return [
        element.geometry.mesh
        for link in urdf.links
        for element in (*link.visuals, *link.collisions)
        if element.geometry.mesh is not None
    ]


def test_lazy_profile_urdf_matches_eager_load_and_parses_meshes_on_access():
    from fabrics_sim.utils.path_utils import get_robot_urdf_path

    # The URDF-sourced profile: a USD profile's limits come from its USD, not its URDF.
    profile = RobotProfile(RIZON_SHARPA_PROFILE_CFG.replace(usd_dir=None, usd_model=None))
    profile.load_urdf()
    lazy = profile.urdf
    eager = urchin.URDF.load(
        get_robot_urdf_path(profile.cfg.asset_tree, profile.cfg.urdf_dir, profile.cfg.urdf_model)
    )

    assert [j.name for j in lazy.joints] == [j.name for j in eager.joints]
    assert [link.name for link in lazy.links] == [link.name for link in eager.links]
    assert profile.joint_position_limits == (
        [eager.joint_map[n].limit.lower for n in profile.cfg.joint_names],
        [eager.joint_map[n].limit.upper for n in profile.cfg.joint_names],
    )

    meshes = _mesh_geometries(lazy)
    assert meshes
    assert all(mesh._meshes is None for mesh in meshes)

    for elastomer in active_hand(RIZON_SHARPA_PROFILE_CFG).tactile.finger_bodies.values():
        lazy_mesh = lazy.link_map[elastomer].visuals[0].geometry.mesh
        eager_mesh = eager.link_map[elastomer].visuals[0].geometry.mesh
        assert len(lazy_mesh.meshes) == len(eager_mesh.meshes) > 0
        for lazy_part, eager_part in zip(lazy_mesh.meshes, eager_mesh.meshes, strict=True):
            np.testing.assert_array_equal(lazy_part.vertices, eager_part.vertices)
