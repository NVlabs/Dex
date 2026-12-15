"""The program families follow the profile's active arm (CPU-only).

The two-arm cases run on ``make_dual_arm_profile``, a structural fixture without kinematics:
they cover arm selection and the cspace refusal, which read only the arm list and the joint
ranges. No shipped robot has a second arm, so no node is built on arm 1 here.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from dex_tensors.engine import ExternalInput, Graph, build, external

from dextrah.nodes.kinematics import ConstantsNodeCfg
from dextrah.program.bases import Info
from dextrah.program.contract import arm_port
from dextrah.robots.base import RobotProfile
from dextrah.robots.cell import FkPointOffsetCfg, active_arm
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from dextrah.robots.rizon_sharpa.profile import RIZON_SHARPA_PROFILE_CFG
from dextrah.tasks.action_fabric import cspace_arm
from dextrah.tasks.robot_sensing import RobotSensing
from dextrah.tasks.student_parts import VisionStudent
from tests.test_helpers import make_dual_arm_profile

N = 3
INFO = Info(N, "cpu")
NOISE_FIELDS = (
    "joint_pos_noise_bias",
    "joint_pos_noise_width",
    "joint_vel_noise_bias",
    "joint_vel_noise_width",
    "object_pos_noise_bias",
    "object_pos_noise_width",
    "object_rot_noise_bias",
    "object_rot_noise_width",
)


def build_sensing(
    profile: RobotProfile, arm: int, fk_point_offsets: tuple[FkPointOffsetCfg, ...] = ()
) -> tuple[Graph, RobotSensing, ExternalInput]:
    """RobotSensing on ``arm``, its scene and curriculum stubbed with externals; the
    graph, the sensing and the joint-position external."""
    joints = profile.num_joints
    with build("arm_sensing", profile=profile, info=INFO) as graph:
        joint_pos = external("joint_pos", shape=(N, joints))
        scene = SimpleNamespace(
            articulation=SimpleNamespace(
                joint_pos=joint_pos,
                joint_vel=external("joint_vel", shape=(N, joints)),
                env_origins=external("env_origins", shape=(N, 3)),
            ),
            obj=SimpleNamespace(
                object_root_pos=external("object_root_pos", shape=(N, 3)),
                object_root_quat=external("object_root_quat", shape=(N, 4)),
                object_root_vel=external("object_root_vel", shape=(N, 6)),
            ),
        )
        curriculum = SimpleNamespace(
            adr=SimpleNamespace(
                observation_annealing_coefficient=external("annealing", shape=(N, 1))
            ),
            noise_params=SimpleNamespace(**{f: external(f, shape=(N, 1)) for f in NOISE_FIELDS}),
        )
        sensing = RobotSensing(
            scene=scene,
            curriculum=curriculum,
            constants=ConstantsNodeCfg().make(),
            profile=profile,
            arm=arm,
            robot_height=0.0,
            object_rot_noise_mode="additive",
            fk_point_offsets=fk_point_offsets,
        )
    return graph, sensing, joint_pos


def test_active_arm_is_the_one_active_arm() -> None:
    assert active_arm(KUKA_ALLEGRO_PROFILE_CFG) == 0
    assert active_arm(RIZON_SHARPA_PROFILE_CFG) == 0
    dual = make_dual_arm_profile().cfg
    assert active_arm(dual.replace(active_arms=0)) == 0
    assert active_arm(dual.replace(active_arms=1)) == 1
    with pytest.raises(
        ValueError, match=r"the task drives arms \[0, 1\]; a task drives one active arm"
    ):
        active_arm(dual)


def test_arm_port_names_the_arm() -> None:
    assert arm_port(0, "fk_pos_noisy") == "arm_0_fk_pos_noisy"
    assert arm_port(1, "nominal_joint_pos") == "arm_1_nominal_joint_pos"


@pytest.mark.parametrize("arm", [0, 1])
def test_student_publishes_the_contract_of_its_arm(arm: int) -> None:
    """The insertion contract names the FK channels of the arm the student senses, on either
    arm."""
    fk_noisy = SimpleNamespace(**{arm_port(arm, "pos"): "fk_pos", arm_port(arm, "vel"): "fk_vel"})
    student = SimpleNamespace(
        sensing=SimpleNamespace(arm=arm, fk_noisy=fk_noisy),
        images={"img_left": "left", "img_right": "right"},
        action_mapping=SimpleNamespace(arm_target="arm", hand_target="hand"),
    )
    assert set(VisionStudent.policy_outputs(student)) == {
        "img_left",
        "img_right",
        f"arm_{arm}_fk_pos_noisy",
        "arm_target",
        "hand_target",
    }


def test_cspace_chains_drive_one_arm_and_its_hand() -> None:
    """The whole-joint-vector boundary of the cspace chains: an arm that is not the robot's
    whole joint vector with its hand is refused, whichever arm; one-arm robots pass."""
    for cfg in (KUKA_ALLEGRO_PROFILE_CFG, RIZON_SHARPA_PROFILE_CFG):
        profile = RobotProfile(cfg)
        assert cspace_arm(profile, 0) is profile.get_arm_config(0)
    dual = make_dual_arm_profile()
    for arm, name, span in ((0, "left", "0:5"), (1, "right", "5:10")):
        with pytest.raises(
            ValueError,
            match=rf"arm '{name}' spans joints {span} of 'test_dual_arm''s 10; a cspace action "
            r"chain drives a robot whose joints are exactly one arm and its hand",
        ):
            cspace_arm(dual, arm)
