"""Rizon-Sharpa's real joint/URDF data against the Newton wrench projection.

CPU-only, no Isaac Lab: this checks that NewtonJointWrenchProjection.resolve()
accepts Rizon-Sharpa's actual joint set and URDF-declared axes/types without
raising -- i.e. the structural contract (unique names, supported joint types,
finite unit axes) holds for a second robot, not just the made-up fixture in
test_newton_articulation.py, and that the derived projection actually points
each joint at its own child body.

Body coverage is not under test here: sensor_body_names is built from the
joints' own child bodies, so coverage holds by construction.

What this does NOT check: that each axis's *sign*/direction is correct against
Newton's wrench convention for this robot. That is a physical validation
(known-torque configuration or hardware/sim cross-check), not a structural
one -- see the projection convention in
src/dextrah/newton/wrench_projection.py. A wrong-but-unit axis passes
here and would still produce a plausible-looking, silently wrong
measured_joint_torque. Treat this test as ruling out malformed URDF metadata,
not as proof the sign convention is correct.
"""

from __future__ import annotations

import pytest

from dextrah.newton.wrench_projection import NewtonJointWrenchProjection
from dextrah.robots.base import RobotProfile
from dextrah.robots.rizon_sharpa import RIZON_SHARPA_PROFILE_CFG
from dextrah.robots.rizon_sharpa import constants as rs_constants


def test_rizon_sharpa_urdf_joints_resolve_against_the_wrench_contract() -> None:
    profile = RobotProfile(RIZON_SHARPA_PROFILE_CFG)
    profile.load_urdf()
    joint_map = profile.urdf.joint_map

    target_joint_names = tuple(rs_constants.JOINT_NAMES)
    missing = [name for name in target_joint_names if name not in joint_map]
    assert not missing, f"profile joints missing from the loaded URDF: {missing}"

    joint_defs = [joint_map[name] for name in target_joint_names]
    child_body_names = [joint.child for joint in joint_defs]
    joint_types = [joint.joint_type for joint in joint_defs]
    joint_axes = [joint.axis for joint in joint_defs]

    # Stand in for the Newton JointWrenchSensor's reported bodies: the sensor
    # covers every body in the robot, and the child bodies of the profile's
    # own actuated joints are a subset of that. Deliberately reversed so the
    # sensor order differs from the joint order -- with the two in the same
    # order, sensor_indices would be the identity and the gather assertion
    # below would hold no matter how resolve() computed it.
    sensor_body_names = tuple(reversed(child_body_names))

    projection = NewtonJointWrenchProjection.resolve(
        sensor_body_names=sensor_body_names,
        target_joint_names=target_joint_names,
        joint_child_body_names=child_body_names,
        joint_types=joint_types,
        joint_axes=joint_axes,
        device="cpu",
    )

    # Assert on what resolve() derives, not on what it echoes back: each
    # joint must gather the sensor row for its own child body, every axis
    # must come out unit-norm, and revolute joints must select the angular
    # wrench components while prismatic joints select the linear ones.
    assert projection.target_joint_names == target_joint_names
    for i, name in enumerate(target_joint_names):
        gathered = sensor_body_names[int(projection.sensor_indices[i])]
        assert gathered == child_body_names[i], (
            f"joint {name!r} gathers body {gathered!r}, expected {child_body_names[i]!r}"
        )
        assert projection.joint_axes[i].norm().item() == pytest.approx(1.0, abs=1e-6)
        assert bool(projection.uses_torque[i]) is (joint_types[i] != "prismatic")
