"""The producer side of the structural observation record: the coordinates a channel's basis
keys name (``dextrah.envs.observation_basis``), read from the robot and the cfg's cameras, and
the record ``ProgramEnvCfg.observation_contract`` takes from a dry-cycled build."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
from dex_tensors.engine import Program

from dextrah.envs.droid.lift.program_env_cfg import DextrahDroidLiftProgramEnvCfg
from dextrah.envs.kuka_allegro.lift.program_env_cfg import (
    DextrahKukaAllegroLiftDistillProgramEnvCfg,
    DextrahKukaAllegroLiftPoseProgramEnvCfg,
    DextrahKukaAllegroLiftProgramEnvCfg,
)
from dextrah.envs.observation_basis import (
    ACTION,
    CONTACTS,
    FK_POINTS,
    JOINTS,
    TACTILE,
    camera_key,
    observation_coordinate,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.program_env_cfg import (
    DextrahRizonSharpaCspaceFMBDistillVisuotactileProgramEnvCfg,
)
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import (
    DextrahRizonSharpaLiftDistillProgramEnvCfg,
    DextrahRizonSharpaLiftProgramEnvCfg,
)
from dextrah.program.obs_layout import (
    ObservationRecord,
    ObsLayout,
    RoleObs,
    check_observation_contract,
    observation_catalog,
    observation_contract_digest,
)
from dextrah.robots.base import RobotProfile
from tests.program.cases import (
    droid_lift,
    kuka_allegro_cspace_lift,
    kuka_allegro_lift,
    kuka_allegro_lift_distill_depth,
)
from tests.program.conftest import TaskCase
from tests.program.test_generic_suite import _build_case, _dry_cycle, _pin_cut_values


def _coordinate(cfg, key):
    profile = RobotProfile(cfg.profile_cfg)
    profile.load_urdf()
    return observation_coordinate(cfg, profile, key)


def test_ka_lift_pose_and_cspace_actions_differ_in_mode_slices_and_pose_frames():
    cspace = _coordinate(DextrahKukaAllegroLiftProgramEnvCfg(), ACTION)
    pose = _coordinate(DextrahKukaAllegroLiftPoseProgramEnvCfg(), ACTION)

    assert (cspace["mode"], cspace["arm"], cspace["hand"]) == ("cspace", [0, 7], [7, 23])
    assert pose["mode"] == "pose_pca"
    assert (pose["arm"], pose["hand"]) == ([0, 6], [6, 11])
    assert {"pose_frame", "pca_basis_sha256"} <= pose.keys()


def test_refitted_pca_basis_changes_action_coordinate(monkeypatch: pytest.MonkeyPatch) -> None:
    from dextrah.robots.kuka_allegro import cell

    cfg = DextrahKukaAllegroLiftPoseProgramEnvCfg()
    original = _coordinate(cfg, ACTION)
    hand = cell.KUKA_ALLEGRO_CELL.hands["primary"]
    vectors = deepcopy(hand.pca.eigenvectors)
    vectors[0][0] += 0.1
    hands = {"primary": hand.replace(pca=hand.pca.replace(eigenvectors=vectors))}
    monkeypatch.setattr(cell, "KUKA_ALLEGRO_CELL", cell.KUKA_ALLEGRO_CELL.replace(hands=hands))

    refitted = _coordinate(cfg, ACTION)
    assert refitted["pca_basis_sha256"] != original["pca_basis_sha256"]
    assert refitted["hand"] == original["hand"]


def test_pca_basis_integer_and_float_spellings_match(monkeypatch: pytest.MonkeyPatch) -> None:
    from dextrah.robots.rizon_sharpa import cell

    cfg = DextrahRizonSharpaLiftProgramEnvCfg()
    original = _coordinate(cfg, ACTION)
    hand = cell.RIZON_SHARPA_CELL.hands["primary"]
    vectors = deepcopy(hand.pca.eigenvectors)
    vectors[0] = [int(value) for value in vectors[0]]
    hands = {"primary": hand.replace(pca=hand.pca.replace(eigenvectors=vectors))}
    monkeypatch.setattr(cell, "RIZON_SHARPA_CELL", cell.RIZON_SHARPA_CELL.replace(hands=hands))

    assert _coordinate(cfg, ACTION) == original


def test_pca_mean_offset_is_outside_layout_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from dextrah.robots.kuka_allegro import cell

    env, program, record = _dry_cycled(kuka_allegro_lift.CASE, monkeypatch)
    hand = cell.KUKA_ALLEGRO_CELL.hands["primary"]
    offset = tuple((index, value + 0.1) for index, value in hand.pca.offset)
    hands = {"primary": hand.replace(pca=hand.pca.replace(offset=offset))}
    monkeypatch.setattr(cell, "KUKA_ALLEGRO_CELL", cell.KUKA_ALLEGRO_CELL.replace(hands=hands))

    assert env.cfg.observation_contract(program, env.profile) == record


@pytest.mark.parametrize("change", ["offset", "frame"])
def test_fk_point_identity_excludes_calibrated_offset(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from dextrah.robots.droid import cell

    env, program, record = _dry_cycled(droid_lift.CASE, monkeypatch)
    hand = cell.DROID_FR3_CELL.hands["primary"]
    first, *rest = hand.fk_point_offsets
    if change == "offset":
        shifted = first.replace(offset_m=(0.1, 0.2, 0.3))
    elif change == "frame":
        shifted = first.replace(frame_body="panda_link1")
    else:
        raise AssertionError(change)
    hands = {"primary": hand.replace(fk_point_offsets=(shifted, *rest))}
    monkeypatch.setattr(cell, "DROID_FR3_CELL", cell.DROID_FR3_CELL.replace(hands=hands))
    assert env.cfg.observation_contract(program, env.profile) == record


def test_robots_differ_in_joint_and_fk_point_coordinates():
    ka, rs = DextrahKukaAllegroLiftProgramEnvCfg(), DextrahRizonSharpaLiftProgramEnvCfg()

    assert _coordinate(ka, JOINTS) == list(ka.profile_cfg.joint_names)
    assert _coordinate(ka, JOINTS) != _coordinate(rs, JOINTS)
    assert _coordinate(ka, FK_POINTS) != _coordinate(rs, FK_POINTS)
    assert _coordinate(ka, CONTACTS)["order"] != _coordinate(rs, CONTACTS)["order"]


def test_camera_keys_read_the_rendered_stream():
    from dextrah.compat.isaaclab_cfg import IsaacRtxRendererCfg

    stereo = DextrahKukaAllegroLiftDistillProgramEnvCfg()
    stereo.renderer_cfg = IsaacRtxRendererCfg()

    left, right = (_coordinate(stereo, camera_key(stream)) for stream in ("left", "right"))
    assert left["camera"] == stereo.cameras["left"].camera
    assert left["flip"] == "none"
    assert right["flip"] == "rotate180"
    with pytest.raises(ValueError, match="renders no camera stream 'wrist'"):
        _coordinate(stereo, camera_key("wrist"))


@pytest.mark.parametrize("change", ["depth_clip", "flip"])
def test_depth_record_excludes_clip_but_keeps_pixel_order(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    env, program, record = _dry_cycled(kuka_allegro_lift_distill_depth.CASE, monkeypatch)
    camera = env.cfg.cameras["left"]
    if change == "depth_clip":
        camera = camera.replace(depth_clip_far=camera.depth_clip_far + 1.0)
    elif change == "flip":
        camera = camera.replace(flip="rotate180")
    else:
        raise AssertionError(change)
    env.cfg.cameras = {**env.cfg.cameras, "left": camera}
    rebuilt = env.cfg.observation_contract(program, env.profile)

    if change == "depth_clip":
        assert rebuilt == record
    else:
        with pytest.raises(ValueError, match=r"basis\.camera.left\.flip"):
            check_observation_contract(
                rebuilt, observation_catalog(record), roles={"policy": "policy"}, source="depth"
            )


def test_tactile_key_reads_the_active_hands_rig_and_refuses_a_hand_without_one():
    tactile = _coordinate(DextrahRizonSharpaCspaceFMBDistillVisuotactileProgramEnvCfg(), TACTILE)

    assert len(tactile["finger_order"]) == len(tactile["anchor_link_names"]) == 5
    with pytest.raises(ValueError, match="no tactile rig"):
        _coordinate(DextrahKukaAllegroLiftProgramEnvCfg(), TACTILE)


def test_action_coordinate_does_not_require_loaded_joint_limits():
    cfg = DextrahDroidLiftProgramEnvCfg()
    profile = RobotProfile(cfg.profile_cfg)
    unloaded = observation_coordinate(cfg, profile, ACTION)
    profile.load_urdf()
    assert observation_coordinate(cfg, profile, ACTION) == unloaded


def test_unknown_basis_key_is_refused():
    with pytest.raises(ValueError, match="unknown observation basis key 'joint'"):
        _coordinate(DextrahKukaAllegroLiftProgramEnvCfg(), "joint")


def test_home_calibration_does_not_change_layout_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env, program, record = _dry_cycled(kuka_allegro_cspace_lift.CASE, monkeypatch)
    home = list(env.profile.cfg.home_position)
    home[0] += 0.1
    moved = RobotProfile(env.profile.cfg.replace(home_position=home))
    moved.load_urdf()
    rebuilt = env.cfg.observation_contract(program, moved)

    assert rebuilt == record


def test_camera_projection_is_outside_layout_contract() -> None:
    from dextrah.compat.isaaclab_cfg import IsaacRtxRendererCfg, OVRTXRendererCfg

    cfg = DextrahRizonSharpaLiftDistillProgramEnvCfg()
    cfg.renderer_cfg = IsaacRtxRendererCfg()
    calibrated = _coordinate(cfg, camera_key("left"))
    cfg.renderer_cfg = OVRTXRendererCfg()
    centred = _coordinate(cfg, camera_key("left"))

    assert calibrated == centred


@pytest.mark.parametrize("change", ["position", "rotation", "parent"])
def test_camera_mount_calibration_is_outside_layout_contract(
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    from dextrah.compat.isaaclab_cfg import IsaacRtxRendererCfg
    from dextrah.envs.rizon_sharpa.lift.program_env_cfg import (
        DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg,
    )
    from dextrah.robots.rizon_sharpa import cell

    cfg = DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg()
    cfg.renderer_cfg = IsaacRtxRendererCfg()
    original = _coordinate(cfg, camera_key("wrist"))
    cameras = dict(cell.RIZON_SHARPA_CELL.cameras)
    camera = cameras[cfg.cameras["wrist"].camera]
    transform = list(camera.parent_T_cam)
    if change == "position":
        transform[3] += 0.01
        camera = camera.replace(parent_T_cam=tuple(transform))
    elif change == "rotation":
        transform[:3], transform[4:7] = transform[4:7], [-v for v in transform[:3]]
        camera = camera.replace(parent_T_cam=tuple(transform))
    elif change == "parent":
        camera = camera.replace(parent_body="changed_link")
    else:
        raise AssertionError(change)
    cameras[cfg.cameras["wrist"].camera] = camera
    monkeypatch.setattr(cell, "RIZON_SHARPA_CELL", cell.RIZON_SHARPA_CELL.replace(cameras=cameras))
    assert _coordinate(cfg, camera_key("wrist")) == original


def _dry_cycled(
    task_case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> tuple[SimpleNamespace, Program, ObservationRecord]:
    env, program = _build_case(task_case)
    _pin_cut_values(task_case, env, program, monkeypatch)
    _dry_cycle(env, program)
    return env, program, env.cfg.observation_contract(program, env.profile)


def test_a_pose_students_teacher_role_refuses_the_cspace_teachers_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cspace and pose KA lift teachers share their channel names; the pose student's
    teacher input differs from a cspace teacher's policy in its action coordinate and width."""
    _, _, student = _dry_cycled(kuka_allegro_lift.CASE, monkeypatch)
    _, _, cspace = _dry_cycled(kuka_allegro_cspace_lift.CASE, monkeypatch)

    with pytest.raises(ValueError, match=r"teacher\.tensors\[5\]\(last_actions\)"):
        check_observation_contract(
            student, observation_catalog(cspace), roles={"teacher": "policy"}, source="cspace"
        )


def test_a_relabelled_table_records_the_same_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    env, program, record = _dry_cycled(kuka_allegro_cspace_lift.CASE, monkeypatch)
    relabelled = RoleObs(
        **{
            role: ObsLayout(f"{layout.name}_relabelled", layout.parts)
            for role, layout in env.cfg.obs_layouts().roles.items()
        }
    )
    monkeypatch.setattr(type(env.cfg), "obs_layouts", lambda self: relabelled)

    rebuilt = env.cfg.observation_contract(program, env.profile)

    assert observation_contract_digest(rebuilt) == observation_contract_digest(record)


@pytest.mark.parametrize("field", ["pose_target_frame", "pose_frame"])
def test_pose_record_keeps_driven_link_but_excludes_reference_frame(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    env, program, record = _dry_cycled(droid_lift.CASE, monkeypatch)
    (arm,) = env.profile.cfg.arm_configs
    frame = None if field == "pose_target_frame" else "panda_link1"
    moved = RobotProfile(env.profile.cfg.replace(arm_configs=[arm.replace(**{field: frame})]))

    moved.load_urdf()
    rebuilt = env.cfg.observation_contract(program, moved)

    if field == "pose_target_frame":
        assert rebuilt == record
    else:
        with pytest.raises(ValueError, match=r"basis\.action\.pose_frame: built 'panda_link1'"):
            check_observation_contract(
                rebuilt, observation_catalog(record), roles={"policy": "policy"}, source="droid"
            )


def test_a_deploy_host_records_only_the_roles_it_names(monkeypatch: pytest.MonkeyPatch) -> None:
    env, program, record = _dry_cycled(kuka_allegro_cspace_lift.CASE, monkeypatch)
    observations, _aux = program.warmup_returns["get_observations"]

    served = env.cfg.observation_contract(
        program, env.profile, roles=("policy",), observations={"policy": observations["policy"]}
    )

    assert served == {"policy": record["policy"]}


def test_pose_limits_are_outside_layout_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    env, program, record = _dry_cycled(droid_lift.CASE, monkeypatch)
    (arm,) = env.profile.cfg.arm_configs
    lower, upper = arm.pose_limits
    narrowed = RobotProfile(
        env.profile.cfg.replace(
            arm_configs=[arm.replace(pose_limits=(lower, (upper[0] - 0.1, *upper[1:])))]
        )
    )

    narrowed.load_urdf()
    rebuilt = env.cfg.observation_contract(program, narrowed)

    assert rebuilt == record
