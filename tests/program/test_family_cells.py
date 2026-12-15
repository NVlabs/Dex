"""Every family reads its hand and world from the indexed cell."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from dextrah.robots import robot_cell
from dextrah.robots.base import RobotProfile, create_action_layout
from dextrah.robots.cell import FloatingBaseCfg, RobotCellCfg, active_hand
from tests.program.cases.droid_lift import CASE as DROID_LIFT
from tests.program.cases.droid_lift_distill import CASE as DROID_VISION
from tests.program.cases.kuka_allegro_cspace_lift import CASE as KA_LIFT
from tests.program.cases.kuka_allegro_insertion import CASE as KA_INSERTION
from tests.program.cases.kuka_allegro_lift import CASE as KA_VISION
from tests.program.cases.kuka_allegro_pose_lift import CASE as KA_POSE_LIFT
from tests.program.cases.kuka_allegro_reposing import CASE as KA_REPOSING
from tests.program.cases.rizon_sharpa_fmb_distill_vision import CASE as RS_INSERTION_VISION
from tests.program.cases.rizon_sharpa_insertion import CASE as RS_INSERTION
from tests.program.cases.rizon_sharpa_lift import CASE as RS_LIFT
from tests.program.cases.rizon_sharpa_lift_distill_stereo import CASE as RS_VISION
from tests.program.cases.rizon_sharpa_reposing import CASE as RS_REPOSING
from tests.program.conftest import TaskCase, fake_env_for
from tests.program.fakes import patch_robot_cell

TEACHERS = (
    KA_LIFT,
    KA_POSE_LIFT,
    RS_LIFT,
    KA_INSERTION,
    RS_INSERTION,
    KA_REPOSING,
    RS_REPOSING,
    DROID_LIFT,
)
STUDENTS = (KA_VISION, RS_VISION, RS_INSERTION_VISION, DROID_VISION)


def _has_pca(case: TaskCase) -> bool:
    """Whether the case's active hand declares a synergy basis (a parallel gripper has none)."""
    return active_hand(case.cell.profile_cfg).pca is not None


# The families whose hand drives through a synergy basis, the ones the PCA tests apply to.
PCA_CASES = tuple(case for case in TEACHERS if _has_pca(case))


def _with_cell(
    case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> tuple[SimpleNamespace, RobotCellCfg]:
    env = fake_env_for(case.cfg_factory())
    cell = deepcopy(robot_cell(env.profile.cfg.name))
    patch_robot_cell(monkeypatch, cell)
    return env, cell


@pytest.mark.parametrize(
    ("case", "missing"),
    [
        *(pytest.param(case, "world", id=f"world-{case.id}") for case in TEACHERS),
        *(pytest.param(case, "pca", id=f"pca-{case.id}") for case in TEACHERS if _has_pca(case)),
    ],
)
def test_family_refuses_missing_cell_requirements(
    case: TaskCase, missing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, cell = _with_cell(case, monkeypatch)
    if missing == "world":
        cell.world = None
        message = f"cell '{cell.profile_cfg.name}' records no table world"
    elif missing == "pca":
        active_hand(env.profile.cfg).pca = None
        message = "requires the active hand to declare a PCA basis"
    else:
        raise AssertionError(missing)
    with pytest.raises(ValueError, match=message):
        env.cfg.build_program(env)


@pytest.mark.parametrize("case", TEACHERS, ids=lambda case: case.id)
def test_family_builds_on_a_floating_base(case: TaskCase, monkeypatch: pytest.MonkeyPatch) -> None:
    """A free root at a table builds the same graph: nothing in a family reads the base kind."""
    env = fake_env_for(case.cfg_factory())
    fixed = env.cfg.build_program(env).graph.wiring()
    patch_robot_cell(monkeypatch, robot_cell(env.profile.cfg.name).replace(base=FloatingBaseCfg()))
    assert env.cfg.build_program(env).graph.wiring() == fixed


@pytest.mark.parametrize("case", PCA_CASES, ids=lambda case: case.id)
@pytest.mark.parametrize("field", ("limits", "eigenvectors", "offset"))
def test_family_propagates_indexed_pca_to_fabric_and_action_layout(
    case: TaskCase, field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, cell = _with_cell(case, monkeypatch)
    pca = active_hand(env.profile.cfg).pca
    if field == "limits":
        pca.limits[0][0] -= 0.125
    elif field == "eigenvectors":
        row = list(pca.eigenvectors[0])
        row[0] += 0.125
        pca.eigenvectors[0] = row
    elif field == "offset":
        joint, value = pca.offset[0]
        pca.offset[0] = (joint, value + 0.125)
    else:
        raise AssertionError(field)
    program = env.cfg.build_program(env)
    fabric = program.graph.nodes["fabric"].cfg
    assert fabric.hand_pca_eigenvectors == pca.eigenvectors
    assert fabric.hand_pca_offset == pca.offset
    pose_profile = RobotProfile(env.profile.cfg.replace(action_mode="pose_pca"))
    pose_profile.load_urdf()
    pose_layout = create_action_layout(pose_profile)
    assert pose_layout.get_arm_layout(0).hand_limits == pca.limits
    if env.profile.cfg.action_mode == "pose_pca":
        mapping = program.graph.nodes["action_mapping"]
        assert torch.equal(mapping.hand_lower, torch.tensor(pca.limits[0]))
        assert torch.equal(mapping.hand_upper, torch.tensor(pca.limits[1]))


@pytest.mark.parametrize("case", TEACHERS, ids=lambda case: case.id)
def test_family_reads_indexed_hand_and_table(
    case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, cell = _with_cell(case, monkeypatch)
    hand = active_hand(env.profile.cfg)
    hand.idle_q = tuple(value + 0.125 for value in hand.idle_q)
    cell.world.table_usd = "replacement_table.usda"
    program = env.cfg.build_program(env)
    assert program.graph.nodes["table"].cfg.table_usd == "replacement_table.usda"
    assert tuple(program.graph.nodes["finger_curl_penalty"].cfg.target_q) == hand.idle_q


@pytest.mark.parametrize("case", STUDENTS, ids=lambda case: case.id)
def test_family_student_reads_indexed_robot_shaders(
    case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, cell = _with_cell(case, monkeypatch)
    cell.world.robot_shader_subpaths = ("Looks/Replacement/Shader",)
    program = env.cfg.build_program(env)
    assert program.graph.nodes["visual_randomization"].cfg.robot_shader_subpaths == (
        "Looks/Replacement/Shader",
    )


@pytest.mark.parametrize("case", STUDENTS, ids=lambda case: case.id)
def test_family_student_reads_indexed_table_shader(
    case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, cell = _with_cell(case, monkeypatch)
    cell.world.table_shader_subpath = "table/Replacement/Shader"
    program = env.cfg.build_program(env)
    assert (
        program.graph.nodes["visual_randomization"].cfg.table_shader_subpath
        == "table/Replacement/Shader"
    )


@pytest.mark.parametrize("case", (KA_INSERTION, RS_INSERTION), ids=lambda case: case.id)
def test_insertion_reads_indexed_contact_bodies(
    case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, cell = _with_cell(case, monkeypatch)
    hand = active_hand(env.profile.cfg)
    body = next(iter(hand.contacts.bodies))
    hand.contacts.bodies[body] = "replacement_contact_body"
    program = env.cfg.build_program(env)
    assert (
        program.graph.nodes["contact_sensors"].cfg.finger_bodies[body] == "replacement_contact_body"
    )


def test_student_reads_indexed_palm(monkeypatch: pytest.MonkeyPatch) -> None:
    env, cell = _with_cell(KA_VISION, monkeypatch)
    hand = active_hand(env.profile.cfg)
    primary_bodies = env.profile.get_arm_config(0).fk_body_names["primary"]
    hand.palm_body = primary_bodies[1]
    program = env.cfg.build_program(env)
    assert program.graph.nodes["palm_pose"].cfg.palm_index == 1
