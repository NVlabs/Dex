"""Program replay uses current camera fields."""

import pytest

from dextrah.deployment.program.scaffold import ScaffoldError, program_scaffold

STEREO = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
WRIST = "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program"


@pytest.mark.parametrize(
    "task,token,field",
    [
        (STEREO, "env.camera_cfg.img_width=80", "camera_cfg"),
        (STEREO, "+env.camera_cfg.img_height=60", "camera_cfg"),
        (STEREO, "env.camera_cfg.use_stereo=true", "camera_cfg"),
        (WRIST, "env.wrist_camera_cfg.img_width=80", "wrist_camera_cfg"),
    ],
)
def test_obsolete_program_camera_fields_are_refused(
    task: str,
    token: str,
    field: str,
) -> None:
    with pytest.raises(ScaffoldError, match=field):
        program_scaffold(task, "cpu", [token])


@pytest.mark.parametrize("task", [STEREO, WRIST])
def test_current_program_camera_fields_replay_without_translation(
    task: str,
) -> None:
    tokens = [
        "env.cameras.left.img_width=80",
        "env.cameras.left.img_width=96",
        "env.cameras.left.img_height=60",
        "env.cameras.left.rand_pos_range_m=0.01",
        "env.cameras.left.mask.threshold_m=1.5",
    ]
    cfg = program_scaffold(task, "cpu", tokens).cfg
    left = cfg.cameras["left"]
    assert (left.img_width, left.img_height, left.rand_pos_range_m) == (96, 60, 0.01)
    assert left.mask.threshold_m == 1.5
    other = cfg.cameras["right" if task == STEREO else "wrist"]
    assert other.img_width == 160
