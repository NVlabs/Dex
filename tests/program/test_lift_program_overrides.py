"""Lift experiment settings remain reachable through the launch gate and the deploy scaffold."""

import pytest

import dextrah.envs
from dextrah.deployment.program.scaffold import ScaffoldError, program_scaffold
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import (
    DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg,
)
from dextrah.nodes.camera_rig import resolve_camera_rig
from dextrah.training.env_overrides import validate_env_override_keys


@pytest.fixture(scope="module")
def task() -> str:
    task_id = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
    dextrah.envs.register_task(task_id)
    return task_id


@pytest.fixture(
    scope="module",
    params=[
        "Dextrah-KukaAllegro-Cspace-Lift-Program",
        "Dextrah-KukaAllegro-Pose-Lift-Program",
        "Dextrah-KukaAllegro-Pose-Lift-Distill-Program",
    ],
)
def lift_task(request: pytest.FixtureRequest) -> str:
    dextrah.envs.register_task(request.param)
    return request.param


@pytest.mark.parametrize(
    "override",
    [
        "env.cameras.left.mask.threshold_m=1.5",
        "env.cameras.left.img_width=96",
        "env.cameras.left.img_height=80",
        "env.cameras.left.data_types=[rgb]",
        "env.cameras.right.parent.stream=left",
        "env.cameras.left.depth_clip_far=3.0",
        "env.cameras.left.rand_rot_range_deg=0.0",
        "env.cameras.left.rand_pos_range_m=0.0",
    ],
)
def test_launch_accepts_lift_camera_experiment_settings(task: str, override: str) -> None:
    validate_env_override_keys(task, "env_cfg_entry_point", [override])


def test_launch_still_rejects_misspelled_camera_settings(task: str) -> None:
    with pytest.raises(ValueError, match="declares no field 'threshold_mm'"):
        validate_env_override_keys(
            task, "env_cfg_entry_point", ["env.cameras.left.mask.threshold_mm=1.5"]
        )


@pytest.mark.parametrize(
    "field",
    [
        "curled_q",
        "hand_pca_eigenvectors",
        "hand_pca_offset",
        "starting_robot_dof_friction_coefficients",
        "starting_robot_dof_armature",
    ],
)
def test_launch_rejects_retired_robot_fields(lift_task: str, field: str) -> None:
    with pytest.raises(ValueError, match=f"declares no field '{field}'"):
        validate_env_override_keys(lift_task, "env_cfg_entry_point", [f"env.{field}=[]"])


@pytest.mark.parametrize(
    ("override", "field"),
    [
        ("env.hand_pca_eigenvectors.0.0=0.0", "hand_pca_eigenvectors"),
        ("env.hand_pca_offset.0=0.0", "hand_pca_offset"),
    ],
)
def test_launch_rejects_nested_retired_robot_fields(
    lift_task: str, override: str, field: str
) -> None:
    with pytest.raises(ValueError, match=f"declares no field '{field}'"):
        validate_env_override_keys(lift_task, "env_cfg_entry_point", [override])


@pytest.mark.parametrize(
    "override",
    [
        "env.robot_cfg.actuators.kuka_allegro_actuators.armature=0.0",
        "env.robot_cfg.actuators.kuka_allegro_actuators.stiffness=100.0",
        "env.robot_cfg.actuators.kuka_allegro_actuators.damping=10.0",
        "env.profile_cfg.active_arms=0",
        "env.profile_cfg.action_mode=pose",
    ],
)
def test_launch_accepts_nested_robot_and_profile_tuning(lift_task: str, override: str) -> None:
    validate_env_override_keys(lift_task, "env_cfg_entry_point", [override])


@pytest.mark.parametrize("field", ["robot_cfg", "profile_cfg"])
def test_launch_rejects_whole_robot_or_profile_replacement(lift_task: str, field: str) -> None:
    with pytest.raises(ValueError, match=f"{field} is structural"):
        validate_env_override_keys(lift_task, "env_cfg_entry_point", [f"env.{field}={{}}"])


@pytest.mark.parametrize(
    ("override", "unknown_field"),
    [
        ("env.robot_cfg.actuators.kuka_allegro_actuators.armatuer=0.0", "armatuer"),
        ("env.profile_cfg.active_arm=0", "active_arm"),
    ],
)
def test_launch_rejects_misspelled_robot_and_profile_settings(
    lift_task: str, override: str, unknown_field: str
) -> None:
    with pytest.raises(ValueError, match=f"declares no field '{unknown_field}'"):
        validate_env_override_keys(lift_task, "env_cfg_entry_point", [override])


# The camera's own numbers (pose, intrinsics, mount link) left the program rigs for the
# robot cell: a run that recorded one of them as an override refuses to replay
# rather than rebuilding with the cell's cameras in place of its own.
KA_FIXED_PAIR_TASK = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
RS_WRIST_TASK = "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program"


@pytest.mark.parametrize(
    ("task_id", "override", "field"),
    [
        (KA_FIXED_PAIR_TASK, "env.cameras.left.camera_pos=[0.1,0.2,0.3]", "camera_pos"),
        (KA_FIXED_PAIR_TASK, "env.cameras.left.focal_length_mm=1.9", "focal_length_mm"),
        (RS_WRIST_TASK, "env.cameras.wrist.mount_pos=[0.0,0.0,0.1]", "mount_pos"),
        (RS_WRIST_TASK, "env.cameras.wrist.parent_body=right_hand_C_MC", "parent_body"),
    ],
)
def test_scaffold_refuses_recorded_camera_geometry(task_id: str, override: str, field: str) -> None:
    with pytest.raises(ScaffoldError, match=f"declares no field '{field}'"):
        program_scaffold(task_id, "cpu", [override])


def test_scaffold_replays_rig_settings_on_the_cell_cameras() -> None:
    env = program_scaffold(
        RS_WRIST_TASK,
        "cpu",
        ["env.cameras.left.depth_clip_far=3.0", "env.cameras.wrist.rand_pos_range_m=0.0"],
    )
    default = DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg()
    name = env.cfg.profile_cfg.name
    assert env.cfg.cameras["left"].depth_clip_far == 3.0
    assert env.cfg.cameras["wrist"].rand_pos_range_m == 0.0
    actual = resolve_camera_rig(
        name,
        env.cfg.cameras,
        fabric_camera_mounts=env.cfg.fabric_camera_mounts,
        renderer_cfg=env.cfg.renderer_cfg,
    ).source_cfgs
    expected = resolve_camera_rig(
        name,
        default.cameras,
        fabric_camera_mounts=default.fabric_camera_mounts,
        renderer_cfg=env.cfg.renderer_cfg,
    ).source_cfgs
    for stream in actual:
        for field in (
            "pos",
            "quat_xyzw",
            "parent_link",
            "intrinsic_matrix",
            "intrinsics_source_resolution",
        ):
            assert getattr(actual[stream], field) == getattr(expected[stream], field)
