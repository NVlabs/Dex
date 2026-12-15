"""Reposing spec validation, teacher layouts and action mapping.

Every refusal is pinned by its words;
the teacher records' layouts against the reposing teachers' policy channels and their hand modes
against their tasks' specs; a teacher whose mode or layout differs from the student's is
refused; the spec's hand mode selects the ``ActionFabric`` mapping; and an ``env.*`` override
naming a structural member is refused at any depth.
"""

from __future__ import annotations

import math
from dataclasses import replace

import gymnasium as gym
import pytest

import dextrah.envs.rizon_sharpa.cspace_reposing.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.kuka_allegro.cspace_reposing.obs_layouts import (
    KA_REPOSING_TEACHER,
)
from dextrah.envs.kuka_allegro.cspace_reposing.spec import (
    KUKA_ALLEGRO_CONTACT_GATE,
    KUKA_ALLEGRO_REPOSING,
)
from dextrah.envs.program_env_cfg import TableCfg
from dextrah.envs.rizon_sharpa.cspace_reposing.obs_layouts import (
    RS_REPOSING_TEACHER,
)
from dextrah.envs.rizon_sharpa.cspace_reposing.spec import (
    RIZON_SHARPA_REPOSING,
    RIZON_SHARPA_REPOSING_TEACHER,
)
from dextrah.fabric.world import load_fabric_table_geometry
from dextrah.nodes.reposing import RelativeArmAbsoluteHandActionMappingNode
from dextrah.program.obs_layout import ACTION_DIM, ObsLayout
from dextrah.program.specs.insertion import PEG93_PHYSICS, PEG93_USD
from dextrah.program.specs.reposing import (
    CENTER_ERROR,
    HAND_ACTION_MODES,
    KEYPOINT_ERROR,
    FingertipForcePenaltySpec,
    GravityAnnealSpec,
    ReposingGoalSpec,
    ReposingObjectSpec,
    ReposingSpec,
    ReposingStartSpec,
)
from dextrah.tasks import lift as lift
from dextrah.tasks.nodes.actions import RelativeActionTargetsNode
from dextrah.training.env_overrides import env_override_key_problems
from tests.program.cases.kuka_allegro_cspace_lift import CASE as KA_CSPACE_PROGRAM
from tests.program.conftest import fake_env_for

KA_REPOSING_ID = "Dextrah-KukaAllegro-Cspace-Reposing-Program"
RS_REPOSING_ID = "Dextrah-RizonSharpa-Cspace-Reposing-Program"


# The reposing teachers' policy observation channels, in the order their networks
# read them.
KA_TEACHER_LAYOUT = (
    ("joint_pos_noisy", 23),
    ("arm_0_fk_pos_noisy", 15),
    ("object_pos_noisy", 3),
    ("object_rot_noisy", 4),
    ("object_goal", 3),
    ("multi_object_idx_onehot", 1),
    ("object_scale", 1),
    ("last_actions", 23),
    ("fabric_q", 23),
    ("contact_forces_obs", 15),
    ("object_goal_quat", 4),
    ("pc_obs", 192),
)
RS_TEACHER_LAYOUT = (
    ("joint_pos_noisy", 29),
    ("arm_0_fk_pos_noisy", 18),
    ("object_pos_noisy", 3),
    ("object_rot_noisy", 4),
    ("object_goal", 3),
    ("multi_object_idx_onehot", 1),
    ("object_scale", 1),
    ("last_actions", 29),
    ("fabric_q", 29),
    ("contact_forces_obs", 15),
    ("contact_force_palm", 3),
    ("object_goal_quat", 4),
    ("pc_obs", 192),
)


# ── the registered specs ─────────────────────────────────────────────────────────


def test_kuka_allegro_spec_is_the_base_variant() -> None:
    spec = KUKA_ALLEGRO_REPOSING
    assert spec.name == "kuka_allegro_reposing"
    assert spec.contact_gate is None
    assert spec.gravity_anneal is None
    assert spec.fingertip_force_penalty is None


def test_rizon_sharpa_spec_is_the_base_variant() -> None:
    spec = RIZON_SHARPA_REPOSING
    assert spec.name == "rizon_sharpa_reposing"
    assert spec.contact_gate is None
    assert spec.gravity_anneal is None
    assert spec.fingertip_force_penalty is None


def test_rizon_sharpa_table_xy_is_the_fabric_world() -> None:
    """The spawn uses the fabric world's table centre."""
    table_pos, _ = load_fabric_table_geometry("rizon4s_sharpa_boxes")
    spawn = RIZON_SHARPA_REPOSING.spawn
    assert (spawn.x_center_m, spawn.y_center_m) == tuple(table_pos[:2])


def test_peg_aux_box_is_optional() -> None:
    """A peg without a students' aux box is a valid peg (a teacher need not label it)."""
    peg = replace(_PEG, aux_keypoint_half_extents_m=None)
    assert peg.aux_keypoint_half_extents_m is None


# ── refusals, by their words ─────────────────────────────────────────────────────

_KA = KUKA_ALLEGRO_REPOSING
FMB_PEG_BASE_QUAT_XYZW = (1.0, 0.0, 0.0, 0.0)
_PEG = ReposingObjectSpec(
    kind="fmb_peg",
    spheres_only=False,
    fmb_peg_usd_path=PEG93_USD,
    peg_base_quat_xyzw=FMB_PEG_BASE_QUAT_XYZW,
    peg_physics=PEG93_PHYSICS,
    aux_keypoint_half_extents_m=(0.0264, 0.0099, 0.075),
)
FIXED_GOAL = ReposingGoalSpec(
    kind="fixed",
    inset_m=None,
    z_range_m=None,
    fixed_position_m=(0.0, 0.0, 0.75),
    roll_range_rad=(0.0, 0.0),
    pitch_range_rad=(math.pi, math.pi),
    yaw_range_rad=(0.0, 0.0),
    resample_threshold_m=0.0,
)
_PENALTY = FingertipForcePenaltySpec(
    scale=1.0, threshold=0.0, adr_start=20.0, adr_end=50.0, max=None
)

REFUSALS = {
    "hand_mode_missing": (
        lambda: replace(_KA.action, hand_action_mode=None),
        ValueError,
        "ReposingActionSpec.hand_action_mode is required: 'relative' or 'absolute_hand' — there is no default",
    ),
    "hand_mode_unknown": (
        lambda: replace(_KA.action, hand_action_mode="absolute"),
        ValueError,
        "ReposingActionSpec.hand_action_mode must be one of ('relative', 'absolute_hand'); got 'absolute'",
    ),
    "teacher_hand_mode_missing": (
        lambda: replace(RIZON_SHARPA_REPOSING_TEACHER, hand_action_mode=None),
        ValueError,
        "TeacherRecord.hand_action_mode is required",
    ),
    "teacher_hand_mode_unknown": (
        lambda: replace(RIZON_SHARPA_REPOSING_TEACHER, hand_action_mode="pose_pca"),
        ValueError,
        "TeacherRecord.hand_action_mode must be one of ('relative', 'absolute_hand'); got 'pose_pca'",
    ),
    "teacher_layout_not_a_layout": (
        lambda: replace(RIZON_SHARPA_REPOSING_TEACHER, policy_layout=RS_TEACHER_LAYOUT),
        TypeError,
        "TeacherRecord.policy_layout must be a ObsLayout",
    ),
    "max_delta_zero": (
        lambda: replace(_KA.action, max_delta_rad=0.0),
        ValueError,
        "ReposingActionSpec.max_delta_rad must be > 0.0",
    ),
    "error_measure_unknown": (
        lambda: replace(KEYPOINT_ERROR, measure="l2"),
        ValueError,
        "ReposingErrorSpec.measure must be 'keypoint' or 'center'; got 'l2'",
    ),
    "keypoint_without_extent": (
        lambda: replace(KEYPOINT_ERROR, keypoint_half_extent_m=None),
        TypeError,
        "ReposingErrorSpec.keypoint_half_extent_m must be a number; got None",
    ),
    "center_with_extent": (
        lambda: replace(CENTER_ERROR, keypoint_half_extent_m=0.15),
        ValueError,
        "ReposingErrorSpec.keypoint_half_extent_m must be None for the center error",
    ),
    "penalty_without_sensing": (
        lambda: replace(_KA, contact_sensing=False, fingertip_force_penalty=_PENALTY),
        ValueError,
        "ReposingSpec.fingertip_force_penalty requires contact_sensing; it reads the contact forces",
    ),
    "gate_without_sensing": (
        lambda: replace(_KA, contact_sensing=False, contact_gate=KUKA_ALLEGRO_CONTACT_GATE),
        ValueError,
        "ReposingSpec.contact_gate requires contact_sensing",
    ),
    "fixed_goal_resamples": (
        lambda: replace(FIXED_GOAL, resample_threshold_m=0.02),
        ValueError,
        "ReposingGoalSpec.resample_threshold_m=0.02: a fixed goal cannot resample — the redraw "
        "is the same pose; state 0.0",
    ),
    "fixed_goal_orientation_free": (
        lambda: replace(FIXED_GOAL, yaw_range_rad=(-0.1, 0.1)),
        ValueError,
        "ReposingGoalSpec.yaw_range_rad must pin one value (v, v) for a fixed goal",
    ),
    "fixed_goal_with_inset": (
        lambda: replace(FIXED_GOAL, inset_m=0.05),
        ValueError,
        "ReposingGoalSpec.inset_m must be None for a fixed goal",
    ),
    "sampled_goal_with_position": (
        lambda: replace(_KA.goal, fixed_position_m=(0.0, 0.0, 0.5)),
        ValueError,
        "ReposingGoalSpec.fixed_position_m must be None for a sampled goal",
    ),
    "goal_range_inverted": (
        lambda: replace(_KA.goal, roll_range_rad=(1.0, -1.0)),
        ValueError,
        "ReposingGoalSpec.roll_range_rad has lo > hi",
    ),
    "goal_kind_unknown": (
        lambda: replace(_KA.goal, kind="random"),
        ValueError,
        "ReposingGoalSpec.kind must be one of ('sampled', 'fixed'); got 'random'",
    ),
    "object_kind_unknown": (
        lambda: replace(_KA.object, kind="cube"),
        ValueError,
        "ReposingObjectSpec.kind must be one of ('primitive', 'fmb_peg'); got 'cube'",
    ),
    "peg_with_spheres": (
        lambda: replace(_PEG, spheres_only=True),
        ValueError,
        "ReposingObjectSpec.spheres_only selects primitive shapes; the FMB peg has none",
    ),
    "peg_usd_missing": (
        lambda: replace(_PEG, fmb_peg_usd_path="/nonexistent/peg.usd"),
        FileNotFoundError,
        "ReposingObjectSpec.fmb_peg_usd_path: no file at '/nonexistent/peg.usd'",
    ),
    "peg_without_base_quat": (
        lambda: replace(_PEG, peg_base_quat_xyzw=None),
        ValueError,
        "ReposingObjectSpec.peg_base_quat_xyzw is required for the FMB peg; "
        "state its canonical orientation and physics explicitly",
    ),
    "peg_without_physics": (
        lambda: replace(_PEG, peg_physics=None),
        ValueError,
        "ReposingObjectSpec.peg_physics is required for the FMB peg",
    ),
    "peg_base_quat_not_unit": (
        lambda: replace(_PEG, peg_base_quat_xyzw=(1.0, 1.0, 0.0, 0.0)),
        ValueError,
        "ReposingObjectSpec.peg_base_quat_xyzw must be a unit XYZW quaternion",
    ),
    "peg_physics_not_a_spec": (
        lambda: replace(_PEG, peg_physics={"contact_offset": 0.001}),
        TypeError,
        "ReposingObjectSpec.peg_physics must be a ObjectPhysicsSpec",
    ),
    "peg_aux_box_flat": (
        lambda: replace(_PEG, aux_keypoint_half_extents_m=(0.0264, 0.0, 0.0750)),
        ValueError,
        "ReposingObjectSpec.aux_keypoint_half_extents_m must be positive on every axis",
    ),
    "primitive_with_usd": (
        lambda: replace(_KA.object, fmb_peg_usd_path=PEG93_USD),
        ValueError,
        "ReposingObjectSpec.fmb_peg_usd_path must be None for a primitive object",
    ),
    "primitive_with_base_quat": (
        lambda: replace(_KA.object, peg_base_quat_xyzw=FMB_PEG_BASE_QUAT_XYZW),
        ValueError,
        "ReposingObjectSpec.peg_base_quat_xyzw must be None for a primitive object",
    ),
    "primitive_with_physics": (
        lambda: replace(_KA.object, peg_physics=PEG93_PHYSICS),
        ValueError,
        "ReposingObjectSpec.peg_physics must be None for a primitive object",
    ),
    "primitive_with_aux_box": (
        lambda: replace(_KA.object, aux_keypoint_half_extents_m=(0.0264, 0.0099, 0.0750)),
        ValueError,
        "ReposingObjectSpec.aux_keypoint_half_extents_m must be None for a primitive object",
    ),
    "band_without_randomize": (
        lambda: replace(_KA.start, randomize_joint_pos=False),
        ValueError,
        "ReposingStartSpec.joint_pos_lower must be None without randomize_joint_pos (the profile home)",
    ),
    "randomize_without_band": (
        lambda: ReposingStartSpec(
            randomize_joint_pos=True, joint_pos_lower=None, joint_pos_upper=None
        ),
        ValueError,
        "ReposingStartSpec.joint_pos_lower and joint_pos_upper are required with randomize_joint_pos",
    ),
    "band_inverted": (
        lambda: replace(_KA.start, joint_pos_lower=(0.5, *_KA.start.joint_pos_lower[1:])),
        ValueError,
        "ReposingStartSpec.joint_pos_lower exceeds joint_pos_upper at joints [0]",
    ),
    "band_lengths_differ": (
        lambda: replace(_KA.start, joint_pos_upper=_KA.start.joint_pos_upper[:-1]),
        ValueError,
        "ReposingStartSpec.joint_pos_upper must have 23 entries",
    ),
    "spawn_center_numeric_string": (
        lambda: replace(_KA.spawn, x_center_m="-0.60"),
        TypeError,
        "ReposingSpawnSpec.x_center_m must be a number; got '-0.60'",
    ),
    "spawn_center_bool": (
        lambda: replace(_KA.spawn, y_center_m=True),
        TypeError,
        "ReposingSpawnSpec.y_center_m must be a number; got True",
    ),
    "range_entry_numeric_string": (
        lambda: GravityAnnealSpec(z_component=("0.5", -9.81)),
        TypeError,
        "GravityAnnealSpec.z_component must be a tuple of numbers; got ('0.5', -9.81)",
    ),
    "range_entry_bool": (
        lambda: GravityAnnealSpec(z_component=(True, -9.81)),
        TypeError,
        "GravityAnnealSpec.z_component must be a tuple of numbers; got (True, -9.81)",
    ),
    "band_entry_bool": (
        lambda: replace(_KA.start, joint_pos_lower=(True, *_KA.start.joint_pos_lower[1:])),
        TypeError,
        "ReposingStartSpec.joint_pos_lower must be a tuple of numbers; got (True, ",
    ),
    "penalty_ramp_empty": (
        lambda: replace(_PENALTY, adr_end=20.0),
        ValueError,
        "FingertipForcePenaltySpec.adr_end=20.0 must exceed adr_start=20.0",
    ),
    "penalty_off": (
        lambda: replace(_PENALTY, scale=0.0),
        ValueError,
        "FingertipForcePenaltySpec.scale must be > 0.0; got 0.0",
    ),
    "gate_thumb_among_others": (
        lambda: replace(KUKA_ALLEGRO_CONTACT_GATE, other_fingers=("index", "thumb")),
        ValueError,
        "ContactGateSpec.other_fingers must be a non-empty tuple of distinct finger names without the thumb",
    ),
    "spec_part_wrong_type": (
        lambda: replace(_KA, error=_KA.action),
        TypeError,
        "ReposingSpec.error must be a ReposingErrorSpec",
    ),
    "spec_name_empty": (
        lambda: replace(_KA, name=""),
        TypeError,
        "ReposingSpec.name must be a non-empty string",
    ),
}


@pytest.mark.parametrize("case", tuple(REFUSALS))
def test_spec_refuses_in_words(case: str) -> None:
    build, error, words = REFUSALS[case]
    with pytest.raises(error) as raised:
        build()
    assert words in str(raised.value)


def test_spec_numbers_may_be_ints() -> None:
    """A number is an int or a float by type; only bools and strings are refused."""
    assert GravityAnnealSpec(z_component=(0, -9.81)).z_component == (0, -9.81)
    assert replace(_KA.spawn, x_center_m=-1).x_center_m == -1


@pytest.mark.parametrize("task_id", [KA_REPOSING_ID, RS_REPOSING_ID])
@pytest.mark.parametrize("preset", ["physx", "newton_mjwarp"])
@pytest.mark.parametrize("per_env", [True, False, None])
def test_reposing_spawn_mode_is_explicit_and_backend_validated(
    task_id: str, preset: str, per_env: bool | None
) -> None:
    from dextrah.envs.program_env_cfg import validate_program_cfg
    from tests.program.newton_capacity import resolve_stated

    cfg = resolve_stated(gym.spec(task_id).kwargs["env_cfg_entry_point"](), preset)
    assert cfg.spawn_objects_per_env is True
    cfg.spawn_objects_per_env = per_env
    if per_env is None:
        error = "spawn_objects_per_env must be an explicit bool"
    elif preset == "physx" and not per_env:
        error = "spawn_objects_per_env must be True on PhysX for a heterogeneous"
    else:
        validate_program_cfg(cfg)
        assert cfg.spawn_objects_per_env is per_env
        assert cfg.spawns_objects_per_env() is per_env
        return
    with pytest.raises(ValueError, match=error):
        validate_program_cfg(cfg)


# ── the teacher records: layouts, hand modes, teacher mismatch ─────────────────


def _resolved(layout: ObsLayout, action_dim: int) -> tuple[tuple[str, int], ...]:
    return tuple(
        (part.name, action_dim if part.width == ACTION_DIM else part.width) for part in layout.parts
    )


@pytest.mark.parametrize(
    "spec, trained, layout, action_dim",
    (
        (KUKA_ALLEGRO_REPOSING, KA_REPOSING_TEACHER.roles["policy"], KA_TEACHER_LAYOUT, 23),
        (RIZON_SHARPA_REPOSING, RS_REPOSING_TEACHER.roles["policy"], RS_TEACHER_LAYOUT, 29),
    ),
    ids=("kuka_allegro", "rizon_sharpa"),
)
def test_reposing_teacher_policy_is_the_trained_layout(
    spec: ReposingSpec, trained: ObsLayout, layout: tuple, action_dim: int
) -> None:
    """Each robot's reposing teacher policy has the trained teacher networks' channels and
    widths, and its task acts in the relative hand mode."""
    assert _resolved(trained, action_dim) == layout
    assert spec.start.joint_pos_lower is not None
    assert action_dim == len(spec.start.joint_pos_lower)
    assert spec.action.hand_action_mode == "relative"


def test_teacher_record_is_the_trained_reposing_policy() -> None:
    """The teacher record reads the trained reposing policy and acts in its task's hand mode."""
    teacher = RIZON_SHARPA_REPOSING_TEACHER
    assert teacher.policy_layout is RS_REPOSING_TEACHER.roles["policy"]
    assert teacher.hand_action_mode == RIZON_SHARPA_REPOSING.action.hand_action_mode


# ── the hand mode's wiring and the structural members ───────────────────────────


@pytest.mark.parametrize("mode", HAND_ACTION_MODES)
def test_action_fabric_builds_the_spec_modes_mapping(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """``ReposingActionSpec.hand_absolute`` is the ``ActionFabric`` argument: on the KA
    cspace program it selects the relative or the absolute-hand mapping."""
    action = replace(_KA.action, hand_action_mode=mode)
    assert action.hand_absolute is (mode == "absolute_hand")
    real = lift.ActionFabric

    def action_fabric(**kwargs: object) -> object:
        return real(**{**kwargs, "hand_absolute": action.hand_absolute})

    monkeypatch.setattr(lift, "ActionFabric", action_fabric)
    cfg = KA_CSPACE_PROGRAM.cfg_factory()
    program = cfg.build_program(fake_env_for(cfg, num_envs=2))
    mapping = program.graph.nodes["action_mapping"]
    expected = (
        RelativeArmAbsoluteHandActionMappingNode
        if action.hand_absolute
        else RelativeActionTargetsNode
    )
    assert type(mapping) is expected
    assert mapping.cfg.max_delta == action.max_delta_rad


@pytest.mark.parametrize("task_id", [KA_REPOSING_ID, RS_REPOSING_ID])
def test_a_reposing_program_cfg_refuses_a_spec_fact_at_any_depth(task_id: str) -> None:
    """Structural spec facts remain unavailable as env overrides; spawn mode is a knob."""
    tokens = (
        "env.hand_action_mode=absolute_hand",
        "env.hand_action_mode.x=1",
        "++env.hand_action_mode=absolute_hand",
        "env.object_kind=fmb_peg",
        "env.object_kind.usd_path=/tmp/peg.usd",
        "+env.object_kind=fmb_peg",
        "env.table_max_trans=0.05",
        "env.joint_rand_lower=[0.0]",
    )
    cfg = gym.spec(task_id).kwargs["env_cfg_entry_point"]()
    problems = env_override_key_problems(cfg, list(tokens))
    assert len(problems) == len(tokens)
    for token, problem in zip(tokens, problems, strict=True):
        key = token.partition("=")[0].lstrip("+")
        member = key.split(".")[1]
        assert problem == f"{key}: {type(cfg).__name__} declares no field {member!r}", problem


def test_a_reposing_program_cfg_keeps_the_other_knobs() -> None:
    cfg = gym.spec(KA_REPOSING_ID).kwargs["env_cfg_entry_point"]()
    assert (
        env_override_key_problems(
            cfg,
            [
                "env.spawn_objects_per_env=false",
                "env.physics_reset_dwell=1200",
                "env.success_for_adr=0.5",
                "env.profile_cfg.action_mode=cspace",
                "env.table.max_trans=0.05",
                "env.table.max_z_rotation=0.1",
            ],
        )
        == []
    )
    problems = env_override_key_problems(cfg, ["env.profile_cfg={}"])
    assert len(problems) == 1 and "profile_cfg is structural" in problems[0]


@pytest.mark.parametrize("max_trans", [-0.01, math.nan, math.inf])
def test_a_negative_or_non_finite_table_jitter_is_refused_at_build(max_trans: float) -> None:
    """The table jitter is a ± half range: the build refuses a negative or non-finite one (the
    workspace's check), as the spec refused it when it owned the field."""
    cfg = gym.spec(KA_REPOSING_ID).kwargs["env_cfg_entry_point"]()
    cfg.table = TableCfg(max_trans=max_trans, max_z_rotation=0.0)
    with pytest.raises(ValueError, match="table_max_trans and table_max_z_rotation are ± half"):
        cfg.build_program(fake_env_for(cfg, num_envs=2))
