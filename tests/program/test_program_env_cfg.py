"""The ProgramEnvCfg protocol and the KA lift cfgs written on it.

Kit-free: real Isaac Lab cfg classes, no SimulationApp.
"""

import math
from dataclasses import MISSING, FrozenInstanceError, is_dataclass
from types import SimpleNamespace

import pytest
from dex_tensors.engine import DeployBuild

from dextrah.adr.curriculum import DextrahADR
from dextrah.assets.kuka_allegro.kuka_allegro import KUKA_ALLEGRO_CFG
from dextrah.compat.isaaclab_cfg import (
    ArticulationCfg,
    InteractiveSceneCfg,
    PresetCfg,
    SceneEntityCfg,
    SimulationCfg,
    configclass,
    mdp,
)
from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.envs.kuka_allegro.lift.program_env_cfg import (
    DextrahKukaAllegroLiftProgramEnvCfg,
)
from dextrah.envs.program_env_cfg import (
    CURRENT_RANGE_MATERIAL,
    GRAPH_SAFE_MANAGER,
    OBJECT_ASSET,
    ROBOT_ASSET,
    STRUCTURAL_FIELDS,
    CurriculumCfg,
    KnobRecord,
    ObjectSpawnCfg,
    PhysicsDRCfg,
    ProgramEnvCfg,
    assemble_runtime_cfg,
    freeze,
    physics_dr_initial_ranges,
    resolve_adr_start,
    validate_program_cfg,
    with_initial_ranges,
)
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.envs.rizon_sharpa.cspace_reposing.program_env_cfg import (
    DextrahRizonSharpaCspaceReposingProgramEnvCfg,
)
from dextrah.program import registry
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs
from dextrah.robots.base import RobotProfile, create_action_layout
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from tests.program.cfg_snapshot import CFG_CLASSES
from tests.program.conftest import registered_program_task_ids
from tests.program.newton_capacity import resolve_stated

_ROBOT_MATERIAL = PhysicsDRCfg(
    func=mdp.randomize_rigid_body_material,
    asset=ROBOT_ASSET,
    body_names=".*",
    params={
        "static_friction_range": (1.0, 1.0),
        "dynamic_friction_range": (1.0, 1.0),
        "restitution_range": (1.0, 1.0),
        "num_buckets": 250,
    },
)
_OBJECT_MATERIAL = PhysicsDRCfg(
    func=mdp.randomize_rigid_body_material,
    asset=OBJECT_ASSET,
    params={
        "static_friction_range": (1.0, 1.0),
        "dynamic_friction_range": (1.0, 1.0),
        "restitution_range": (1.0, 1.0),
        "num_buckets": 250,
    },
)
_OBJECT_MASS = PhysicsDRCfg(
    func=mdp.randomize_rigid_body_mass,
    asset=OBJECT_ASSET,
    params={
        "mass_distribution_params": (1.0, 1.0),
        "operation": "scale",
        "distribution": "uniform",
    },
)
_TERMS = {
    "robot_physics_material": _ROBOT_MATERIAL,
    "object_physics_material": _OBJECT_MATERIAL,
    "object_scale_mass": _OBJECT_MASS,
}


@configclass
class MinimalProgramCfg(ProgramEnvCfg):
    """The smallest cfg the protocol accepts: every MISSING set, a robot DR term and the two
    object terms every program randomizes."""

    sim: SimulationCfg = SimulationCfg(dt=1 / 120.0)
    sim_dt = 1 / 120.0
    renderer_cfg: DextrahRendererCfg = DextrahRendererCfg()
    cameras = {}
    objects: ObjectSpawnCfg = ObjectSpawnCfg(spawn_per_env=False)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4, env_spacing=2.5)
    decimation = 2
    episode_length_s = 10.0
    physics_reset_dwell = 0
    profile_cfg = KUKA_ALLEGRO_PROFILE_CFG
    robot_cfg: ArticulationCfg = KUKA_ALLEGRO_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    num_adr_increments: int = 50
    success_for_adr: float = 0.4
    min_steps_for_dr_change = 3000
    physics_adr_initial_ranges = physics_dr_initial_ranges(_TERMS)
    physics_adr_ranges = {
        "robot_physics_material": {"static_friction_range": (0.5, 1.2)},
        "object_physics_material": {"static_friction_range": (0.5, 1.2)},
        "object_scale_mass": {"mass_distribution_params": (0.5, 3.0)},
    }
    adr_custom_cfg_dict = {
        "reward_weights": {"lift_weight": (5.0, 0.0)},
        "observation_annealing": {"coefficient": (0.0, 0.0)},
    }
    static_params_dict = {"reward_weights": {"object_to_goal_weight": 5.0}}

    def physics_dr(self) -> dict[str, PhysicsDRCfg]:
        return _TERMS

    def spawns_objects_per_env(self) -> bool:
        return self.objects.spawn_per_env

    def obs_layouts(self) -> RoleObs:
        return RoleObs(policy=ObsLayout("minimal", (ObsPart("joint_pos", 7),)))


@pytest.mark.parametrize("cfg_class", CFG_CLASSES, ids=lambda cls: cls.__name__)
def test_initial_ranges_knob_moves_no_range_at_its_default(cfg_class):
    # Each task states its physics_dr terms' own initial ranges, so the event
    # terms are the declared ones.
    cfg = cfg_class()
    assert cfg.object_rot_noise_mode == "additive"
    terms = cfg.physics_dr()
    assert with_initial_ranges(terms, cfg.physics_adr_initial_ranges) is terms


@pytest.mark.parametrize("cfg_class", CFG_CLASSES, ids=lambda cls: cls.__name__)
def test_lift_cfgs_validate(cfg_class):
    validate_program_cfg(resolve_presets(cfg_class()))


@pytest.mark.parametrize("cfg_class", CFG_CLASSES, ids=lambda cls: cls.__name__)
def test_lift_cfg_rejects_a_sim_dt_that_disagrees_with_sim_dt(cfg_class):
    # scripts/rl/train.py reads the flat sim_dt; the protocol holds it to
    # the value Isaac Lab steps with.
    cfg = resolve_presets(cfg_class())
    cfg.sim_dt = 2 * cfg.sim.dt
    with pytest.raises(ValueError, match=r"sim_dt=.* disagrees with sim\.dt="):
        validate_program_cfg(cfg)


@pytest.mark.parametrize("preset", ["physx", "newton_mjwarp"])
@pytest.mark.parametrize("cfg_class", CFG_CLASSES, ids=lambda cls: cls.__name__)
def test_ka_lift_table_jitter_is_explicit_on_both_backends(
    preset: str, cfg_class: type[DextrahKukaAllegroLiftProgramEnvCfg]
) -> None:
    jitter = (0.05, 5.0 * math.pi / 180.0)
    cfg = resolve_stated(cfg_class(), preset)
    assert (cfg.table.max_trans, cfg.table.max_z_rotation) == pytest.approx(jitter)
    validate_program_cfg(cfg)
    assert (cfg.table.max_trans, cfg.table.max_z_rotation) == pytest.approx(jitter)


@pytest.mark.parametrize("preset", ["physx", "newton_mjwarp"])
@pytest.mark.parametrize("jitter", [(0.02, 0.1), (0.0, 0.0)])
def test_ka_lift_table_jitter_preserves_explicit_overrides(
    preset: str, jitter: tuple[float, float]
) -> None:
    cfg = resolve_stated(DextrahKukaAllegroLiftProgramEnvCfg(), preset)
    cfg.table.max_trans, cfg.table.max_z_rotation = jitter
    validate_program_cfg(cfg)
    assert (cfg.table.max_trans, cfg.table.max_z_rotation) == jitter


@pytest.mark.parametrize("renderer", ["isaacsim_rtx", "ovrtx", "newton_renderer"])
def test_newton_selects_the_graph_safe_manager_for_every_renderer(renderer: str) -> None:
    # Selected by import path (the robot side reconstructs it without Isaac Lab:
    # test_kit_free_deploy_surface), resolved by Isaac Lab to the manager class, and
    # validated twice (assemble_runtime_cfg re-derives) without a second swap.
    from isaaclab.utils.string import ResolvableString, string_to_callable

    cfg = resolve_stated(DextrahKukaAllegroLiftProgramEnvCfg(), "newton_mjwarp", renderer)
    validate_program_cfg(cfg)
    assemble_runtime_cfg(cfg)
    physics = cfg.sim.physics
    assert isinstance(physics.class_type, ResolvableString)
    assert physics.class_type == GRAPH_SAFE_MANAGER
    assert string_to_callable(physics.class_type).__name__ == "NewtonGraphSafeMJWarpManager"
    assert string_to_callable(physics.solver_cfg.class_type).__name__ == "MJWarpSolver"
    assert physics.to_dict()["class_type"] == GRAPH_SAFE_MANAGER


@pytest.mark.parametrize("renderer", ["isaacsim_rtx", "ovrtx"])
def test_the_program_manager_replaces_only_the_newton_manager(renderer):
    cfg = resolve_stated(DextrahKukaAllegroLiftProgramEnvCfg(), "newton_mjwarp", renderer)
    cfg.sim.physics.class_type = "other.physics:Manager"
    with pytest.raises(ValueError, match="replaces only the Newton manager"):
        validate_program_cfg(cfg)


def test_lift_cfg_keeps_the_protocols_structural_fields():
    # Robot identity only, and the hand's PCA basis is no cfg field (the builder reads it
    # from the robots index): cameras carries per-run knobs (mask.threshold_m,
    # resolution, camera DR) that a launch override must still reach.
    assert DextrahKukaAllegroLiftProgramEnvCfg().structural_fields() == STRUCTURAL_FIELDS


def test_assemble_builds_the_six_lift_terms():
    # The six lift terms use the live-range randomizer for both material terms.
    cfg = resolve_presets(DextrahKukaAllegroLiftProgramEnvCfg())
    assemble_runtime_cfg(cfg)
    robot = SceneEntityCfg("robot", body_names=".*")
    robot_joints = SceneEntityCfg("robot", joint_names=".*")
    scale_uniform = {"operation": "scale", "distribution": "uniform"}
    expected_robot = {
        "robot_physics_material": (
            CURRENT_RANGE_MATERIAL,
            {
                "asset_cfg": robot,
                "static_friction_range": (1.0, 1.0),
                "dynamic_friction_range": (1.0, 1.0),
                "restitution_range": (1.0, 1.0),
                "num_buckets": 250,
            },
        ),
        "robot_joint_stiffness_and_damping": (
            mdp.randomize_actuator_gains,
            {
                "asset_cfg": robot_joints,
                "stiffness_distribution_params": (1.0, 1.0),
                "damping_distribution_params": (1.0, 1.0),
                **scale_uniform,
            },
        ),
        "robot_joint_friction": (
            mdp.randomize_joint_parameters,
            {
                "asset_cfg": robot_joints,
                "friction_distribution_params": (0.0, 0.0),
                **scale_uniform,
            },
        ),
        "robot_joint_armature": (
            mdp.randomize_joint_parameters,
            {
                "asset_cfg": robot_joints,
                "armature_distribution_params": (0.01, 0.01),
                **scale_uniform,
            },
        ),
    }
    expected_object = {
        "object_physics_material": (
            CURRENT_RANGE_MATERIAL,
            {
                "asset_cfg": SceneEntityCfg("object", body_names=".*"),
                "static_friction_range": (1.0, 1.0),
                "dynamic_friction_range": (1.0, 1.0),
                "restitution_range": (1.0, 1.0),
                "num_buckets": 250,
            },
        ),
        "object_scale_mass": (
            mdp.randomize_rigid_body_mass,
            {
                "asset_cfg": SceneEntityCfg("object"),
                "mass_distribution_params": (1.0, 1.0),
                **scale_uniform,
            },
        ),
    }
    terms = vars(cfg.events)
    assert set(terms) == set(expected_robot) | set(expected_object)
    for name, (func, params) in {**expected_robot, **expected_object}.items():
        assert terms[name].func == func, name
        assert terms[name].mode == "reset", name
        assert terms[name].params == params, name
    assert cfg.adr_cfg_dict == {"num_increments": cfg.num_adr_increments, **cfg.physics_adr_ranges}


# ── the protocol's shape ────────────────────────────────────────────────────


def test_curriculum_fields_are_flat_on_the_protocol():
    assert set(CurriculumCfg.__dataclass_fields__) <= set(ProgramEnvCfg.__dataclass_fields__)
    cfg = MinimalProgramCfg()
    assert cfg.num_adr_increments == 50
    assert cfg.enable_adr is True
    assert cfg.enable_adr_advancement is True
    assert cfg.starting_adr_increments == 0
    assert cfg.truncate_episodes_on_success is False
    assert cfg.start_at_max_adr is False


def test_parser_facing_fields_present_and_no_actions_attribute():
    cfg = MinimalProgramCfg()
    assert cfg.sim.device
    assert "physics" in vars(cfg.sim)
    assert cfg.scene.num_envs == 4
    assert not hasattr(cfg, "actions")


def test_declarations_stay_out_of_the_record():
    record = MinimalProgramCfg().to_dict()
    assert {"physics_dr", "structural_fields", "program_inputs", "build_program"}.isdisjoint(record)
    assert (
        MinimalProgramCfg().structural_fields()
        == STRUCTURAL_FIELDS
        == {
            "profile_cfg",
            "robot_cfg",
            "PROGRAM",
        }
    )


def test_build_program_refuses_a_cfg_naming_no_program():
    cfg = MinimalProgramCfg()
    with pytest.raises(ValueError, match="MinimalProgramCfg declares no PROGRAM"):
        cfg.build_program(env=None)
    assert not hasattr(cfg, "adr_cfg_dict")  # refused before the runtime cfg is assembled


def test_build_program_hands_the_inputs_to_the_builder_its_program_names():
    @configclass
    class NamedProgramCfg(MinimalProgramCfg):
        PROGRAM: str = "test_named_program"

        def program_inputs(self):
            return {"increments": self.adr_cfg_dict["num_increments"]}

    saved = registry.snapshot_registry()
    try:
        registry.register_program_builder("test_named_program")(lambda env, **inputs: (env, inputs))
        assert NamedProgramCfg().build_program(env="env") == ("env", {"increments": 50})
    finally:
        registry.restore_registry(saved)


# ── ADR patience: stated by the task ───────────────────────────────────────────────────────


def test_an_unstated_patience_fails_naming_its_key():
    @configclass
    class Unstated(MinimalProgramCfg):
        min_steps_for_dr_change: int = MISSING

    with pytest.raises(ValueError, match="min_steps_for_dr_change"):
        validate_program_cfg(Unstated())


def test_a_patience_below_one_step_is_refused():
    cfg = MinimalProgramCfg()
    cfg.min_steps_for_dr_change = 0
    with pytest.raises(ValueError, match="min_steps_for_dr_change=0: must be >= 1"):
        validate_program_cfg(cfg)


def test_a_timing_override_keeps_the_stated_patience():
    # Nothing re-derives the patience from the episode timing: a run that
    # changes the timing states its own patience too.
    cfg = MinimalProgramCfg()
    cfg.episode_length_s = 20.0
    validate_program_cfg(cfg)
    assert cfg.to_dict()["min_steps_for_dr_change"] == 3000
    assemble_runtime_cfg(cfg)
    assert cfg.min_steps_for_dr_change == 3000


def test_a_stated_patience_is_frozen_like_any_curriculum_field():
    cfg = MinimalProgramCfg()
    cfg.min_steps_for_dr_change = 1000
    validate_program_cfg(cfg)
    freeze(cfg)
    with pytest.raises(FrozenInstanceError, match="min_steps_for_dr_change"):
        cfg.min_steps_for_dr_change = 2000
    assemble_runtime_cfg(cfg)
    assert cfg.min_steps_for_dr_change == 1000


# ── validate_program_cfg ────────────────────────────────────────────────────


def test_validate_accepts_the_minimal_cfg():
    validate_program_cfg(MinimalProgramCfg())


def test_validate_rejects_a_non_program_cfg():
    with pytest.raises(TypeError, match="not a ProgramEnvCfg"):
        validate_program_cfg(object())


def test_validate_names_every_missing_required_field_of_a_bare_protocol():
    with pytest.raises(ValueError) as info:
        validate_program_cfg(ProgramEnvCfg())
    message = str(info.value)
    for name in (
        "decimation",
        "episode_length_s",
        "scene",
        "profile_cfg",
        "robot_cfg",
        "num_adr_increments",
        "success_for_adr",
        "min_steps_for_dr_change",
        "physics_adr_ranges",
        "physics_adr_initial_ranges",
        "adr_custom_cfg_dict",
        "static_params_dict",
    ):
        assert name in message, name


@pytest.mark.parametrize("field", ["success_for_adr", "physics_reset_dwell"])
def test_validate_reports_a_missing_sentinel_set_later(field: str) -> None:
    cfg = MinimalProgramCfg()
    setattr(cfg, field, MISSING)
    with pytest.raises(ValueError, match=field):
        validate_program_cfg(cfg)


@pytest.mark.parametrize("value", [None, -1, 1.5, True])
def test_physics_reset_dwell_requires_an_explicit_nonnegative_integer(
    value: int | float | None,
) -> None:
    cfg = MinimalProgramCfg()
    cfg.physics_reset_dwell = value
    with pytest.raises(ValueError, match="physics_reset_dwell"):
        validate_program_cfg(cfg)


def test_validate_reports_every_out_of_range_value_at_once():
    cfg = MinimalProgramCfg()
    cfg.success_for_adr = 1.5
    cfg.starting_adr_increments = 60
    cfg.scene.num_envs = 0
    with pytest.raises(ValueError) as info:
        validate_program_cfg(cfg)
    message = str(info.value)
    assert "success_for_adr=1.5" in message
    assert "starting_adr_increments=60" in message
    assert "scene.num_envs=0" in message


@pytest.mark.parametrize("unresolved", [True, False], ids=["preset", "foreign-leaf"])
def test_rs_reposing_reports_its_physics_error(unresolved: bool) -> None:
    cfg = DextrahRizonSharpaCspaceReposingProgramEnvCfg()
    if not unresolved:
        cfg.sim.physics = SimpleNamespace()
    cfg.success_for_adr = 1.5
    assert cfg.spawn_objects_per_env is True
    with pytest.raises(ValueError) as info:
        validate_program_cfg(cfg)
    message = str(info.value)
    assert "is not a valid program cfg" in message
    assert "sim.physics" in message
    assert "physics=physx or physics=newton_mjwarp" in message
    # An unresolved preset is reported alone, as a MISSING field is: each leaf it holds
    # carries the fields only its selection states (the Newton triangle-pair capacity).
    assert ("success_for_adr=1.5" in message) is not unresolved


def test_validate_names_a_zero_decimation_instead_of_dividing_by_it():
    # A zero decimation is reported as the field's own range problem, with the
    # cfg's other problems, before anything counts steps with it.
    cfg = MinimalProgramCfg()
    cfg.decimation = 0
    with pytest.raises(ValueError, match="decimation=0: must be >= 1"):
        validate_program_cfg(cfg)


def test_validate_names_a_zero_sim_dt_instead_of_dividing_by_it():
    cfg = MinimalProgramCfg()
    cfg.sim.dt = 0.0
    with pytest.raises(ValueError, match="sim.dt=0.0: must be > 0"):
        validate_program_cfg(cfg)


def test_validate_reports_malformed_curriculum_leaves():
    cfg = MinimalProgramCfg()
    cfg.adr_custom_cfg_dict = {"reward_weights": {"lift_weight": (5.0,)}}
    cfg.static_params_dict = {"reward_weights": {"object_to_goal_weight": float("nan")}}
    with pytest.raises(ValueError) as info:
        validate_program_cfg(cfg)
    message = str(info.value)
    assert "adr_custom_cfg_dict.reward_weights.lift_weight=(5.0,)" in message
    assert "static_params_dict.reward_weights.object_to_goal_weight=nan" in message


def test_validate_reports_ranges_that_name_no_physics_dr_term_or_param():
    cfg = MinimalProgramCfg()
    cfg.physics_adr_ranges = {
        "robot_physics_material": {"restitution_rang": (0.8, 1.0)},
        "table_mass": {"mass_distribution_params": (1.0, 2.0)},
    }
    with pytest.raises(ValueError) as info:
        validate_program_cfg(cfg)
    message = str(info.value)
    assert "physics_adr_ranges['robot_physics_material']['restitution_rang']" in message
    assert "physics_adr_ranges['table_mass'] names no physics_dr term" in message


def test_validate_reports_a_range_on_a_param_the_term_does_not_interpolate():
    # num_buckets and operation are the term's fixed params: a curriculum on
    # them would reach Isaac Lab as a float at the first reset.
    cfg = MinimalProgramCfg()
    cfg.physics_adr_ranges = {
        "robot_physics_material": {"num_buckets": (100.0, 250.0)},
        "object_scale_mass": {"operation": (0.0, 1.0)},
    }
    with pytest.raises(ValueError) as info:
        validate_program_cfg(cfg)
    message = str(info.value)
    assert (
        "physics_adr_ranges['robot_physics_material']['num_buckets']: the term declares "
        "num_buckets=250, not an ADR range" in message
    )
    assert (
        "physics_adr_ranges['object_scale_mass']['operation']: the term declares "
        "operation='scale', not an ADR range" in message
    )


@pytest.mark.parametrize("missing", ("object_physics_material", "object_scale_mass"))
def test_validate_reports_a_missing_object_range(missing):
    # The term stays declared, so without its range it would run fixed all run.
    cfg = MinimalProgramCfg()
    cfg.physics_adr_ranges = {
        name: ranges for name, ranges in cfg.physics_adr_ranges.items() if name != missing
    }
    with pytest.raises(ValueError, match=rf"no entry for the object terms \['{missing}'\]"):
        validate_program_cfg(cfg)
    # A GraphHost swap builds without validating; the build's assembly refuses it too.
    with pytest.raises(ValueError, match=rf"no entry for the object terms \['{missing}'\]"):
        assemble_runtime_cfg(cfg)


def test_validate_reports_an_undeclared_physics_dr():
    @configclass
    class NoPhysicsDR(MinimalProgramCfg):
        def physics_dr(self) -> dict[str, PhysicsDRCfg]:
            return ProgramEnvCfg.physics_dr(self)

    with pytest.raises(ValueError, match="NoPhysicsDR declares no physics_dr"):
        validate_program_cfg(NoPhysicsDR())


def test_validate_reports_a_term_on_an_unknown_asset():
    @configclass
    class TableDR(MinimalProgramCfg):
        def physics_dr(self) -> dict[str, PhysicsDRCfg]:
            table = PhysicsDRCfg(
                func=mdp.randomize_rigid_body_mass,
                asset="table",
                params={"mass_distribution_params": (1.0, 1.0)},
            )
            return {**super().physics_dr(), "table_mass": table}

    with pytest.raises(ValueError, match=r"physics_dr\['table_mass'\].asset='table'"):
        validate_program_cfg(TableDR())
    with pytest.raises(ValueError, match=r"physics_dr\['table_mass'\].asset='table'"):
        assemble_runtime_cfg(TableDR())


# ── the physics_adr_initial_ranges knob ─────────────────────────────────────


def test_physics_dr_initial_ranges_lists_each_terms_range_params():
    # num_buckets, operation and distribution are fixed params, not ranges.
    expected = {
        "robot_physics_material": {
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (1.0, 1.0),
        },
        "object_physics_material": {
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (1.0, 1.0),
        },
        "object_scale_mass": {"mass_distribution_params": (1.0, 1.0)},
    }
    assert physics_dr_initial_ranges(_TERMS) == expected
    assert MinimalProgramCfg().physics_adr_initial_ranges == expected


def test_unstated_initial_ranges_fail_naming_their_key():
    @configclass
    class Unstated(MinimalProgramCfg):
        physics_adr_initial_ranges: dict[str, dict[str, tuple[float, float]]] = MISSING

    with pytest.raises(ValueError, match="physics_adr_initial_ranges"):
        validate_program_cfg(Unstated())


def test_unmoved_initial_ranges_hand_back_the_terms_themselves():
    assert with_initial_ranges(_TERMS, physics_dr_initial_ranges(_TERMS)) is _TERMS
    assert with_initial_ranges(_TERMS, {}) is _TERMS
    cfg = MinimalProgramCfg()
    assemble_runtime_cfg(cfg)
    params = cfg.events.object_scale_mass.params
    assert params == {"asset_cfg": params["asset_cfg"], **_OBJECT_MASS.params}


def test_a_moved_initial_range_starts_the_event_term_and_the_adr_there():
    # Hydra hands the range back as a list; the term holds the tuple. The ADR
    # stepper reads its level-0 end off the event term (DextrahADR.save_param_ranges).
    cfg = MinimalProgramCfg()
    cfg.physics_adr_initial_ranges["object_scale_mass"]["mass_distribution_params"] = [0.2, 2.0]
    terms = with_initial_ranges(cfg.physics_dr(), cfg.physics_adr_initial_ranges)
    assert terms["object_scale_mass"].params == {
        **_OBJECT_MASS.params,
        "mass_distribution_params": (0.2, 2.0),
    }
    assert terms["robot_physics_material"] is _ROBOT_MATERIAL
    validate_program_cfg(cfg)
    assemble_runtime_cfg(cfg)
    params = cfg.events.object_scale_mass.params
    assert params["mass_distribution_params"] == (0.2, 2.0)
    assert cfg.adr_cfg_dict["object_scale_mass"] == {"mass_distribution_params": (0.5, 3.0)}
    adr = DextrahADR(
        SimpleNamespace(get_term_cfg=lambda name: getattr(cfg.events, name)),
        cfg.adr_cfg_dict,
        cfg.adr_custom_cfg_dict,
    )
    adr.set_num_increments(25)  # halfway from (0.2, 2.0) to (0.5, 3.0)
    assert params["mass_distribution_params"] == pytest.approx((0.35, 2.5))
    assert _OBJECT_MASS.params["mass_distribution_params"] == (1.0, 1.0)
    assert MinimalProgramCfg().physics_adr_initial_ranges == physics_dr_initial_ranges(_TERMS)


def test_initial_ranges_the_terms_refuse_are_named_together():
    cfg = MinimalProgramCfg()
    cfg.physics_adr_initial_ranges = {
        "table_mass": {"mass_distribution_params": (1.0, 2.0)},
        "robot_physics_material": {
            "num_buckets": (100.0, 250.0),
            "restitution_rang": (0.8, 1.0),
            "static_friction_range": (0.5,),
        },
        "object_scale_mass": None,
    }
    with pytest.raises(ValueError) as info:
        validate_program_cfg(cfg)
    message = str(info.value)
    for problem in (
        "physics_adr_initial_ranges['table_mass'] names no physics_dr term",
        "physics_adr_initial_ranges['robot_physics_material']['num_buckets']: the term declares "
        "num_buckets=250, not an ADR range",
        "physics_adr_initial_ranges['robot_physics_material']['restitution_rang'] is not a param of that term",
        "physics_adr_initial_ranges['robot_physics_material']['static_friction_range']=(0.5,): "
        "must be two finite numbers",
        "physics_adr_initial_ranges['object_scale_mass']=None: must be a mapping of param -> range",
    ):
        assert problem in message
    # A deploy host builds without validating: the build refuses too.
    with pytest.raises(ValueError, match="names no physics_dr term"):
        assemble_runtime_cfg(cfg)
    cfg.physics_adr_initial_ranges = None
    with pytest.raises(ValueError, match="physics_adr_initial_ranges=None: must be a mapping"):
        validate_program_cfg(cfg)


# ── freeze ──────────────────────────────────────────────────────────────────


def test_freeze_refuses_task_and_curriculum_writes():
    cfg = MinimalProgramCfg()
    cfg.episode_length_s = 5.0  # unfrozen: writes freely
    freeze(cfg)
    with pytest.raises(FrozenInstanceError, match="episode_length_s"):
        cfg.episode_length_s = 6.0
    with pytest.raises(FrozenInstanceError, match="num_adr_increments"):
        cfg.num_adr_increments = 3
    with pytest.raises(FrozenInstanceError, match="decimation"):
        cfg.decimation = 4
    with pytest.raises(AttributeError, match="declares no field"):
        cfg.goal_tolerance = 0.2  # undeclared: refused before the freeze is consulted
    assert cfg.episode_length_s == 5.0
    assert "__frozen__" not in cfg.to_dict()


def test_freeze_guards_the_cfg_and_its_records_only():
    # The guards are ProgramEnvCfg.__setattr__ and KnobRecord.__setattr__: a
    # nested Isaac Lab cfg and an in-place edit of a curriculum table are not
    # refused. The lifecycle keeps the record honest by order (record, then
    # freeze, then nothing), not by depth — a recursive freeze would flip the
    # last two writes on purpose.
    cfg = MinimalProgramCfg()
    validate_program_cfg(cfg)
    record = cfg.to_dict()
    freeze(cfg)
    with pytest.raises(FrozenInstanceError, match="sim"):
        cfg.sim = cfg.sim
    cfg.sim.dt = 0.001
    cfg.adr_custom_cfg_dict["reward_weights"]["lift_weight"] = (99.0, 0.0)
    assert cfg.sim.dt != record["sim"]["dt"]
    assert cfg.adr_custom_cfg_dict["reward_weights"]["lift_weight"] != tuple(
        record["adr_custom_cfg_dict"]["reward_weights"]["lift_weight"]
    )


def _is_preset_of_knob_records(value: object) -> bool:
    if not isinstance(value, PresetCfg):
        return False
    # The underscored fields are the preset's alias bookkeeping, not choices.
    choices = [name for name in type(value).__dataclass_fields__ if not name.startswith("_")]
    return all(
        getattr(value, name) is None or isinstance(getattr(value, name), KnobRecord)
        for name in choices
    )


@pytest.mark.parametrize("task", registered_program_task_ids())
def test_every_knob_record_refuses_an_undeclared_name_and_freezes_with_the_cfg(task: str) -> None:
    import gymnasium as gym

    cfg = gym.spec(task).kwargs["env_cfg_entry_point"]()
    records = {
        name: getattr(cfg, name)
        for name in type(cfg).__dataclass_fields__
        if isinstance(getattr(cfg, name), KnobRecord)
    }
    # Every builder knob record is a KnobRecord: a dextrah configclass field
    # that is not one is a record the freeze would miss. A preset field holds one
    # record per choice, each of them a KnobRecord (or None, the choice of no record).
    unguarded = sorted(
        name
        for name in type(cfg).__dataclass_fields__
        if name not in records
        and is_dataclass(getattr(cfg, name))
        and type(getattr(cfg, name)).__module__.startswith("dextrah.envs.")
        and name != "renderer_cfg"
        and not _is_preset_of_knob_records(getattr(cfg, name))
    )
    assert not unguarded, f"{task}: records outside KnobRecord: {unguarded}"
    assert records, f"{task} holds no knob record"
    for record in records.values():
        field = next(iter(type(record).__dataclass_fields__))
        setattr(record, field, getattr(record, field))  # unfrozen: writes freely
        with pytest.raises(AttributeError, match="declares no field 'no_such_knob'"):
            record.no_such_knob = 0.0  # a misspelt knob: no builder would read it
        assert "no_such_knob" not in record.to_dict()
    freeze(cfg)
    for name, record in records.items():
        field = next(iter(type(record).__dataclass_fields__))
        with pytest.raises(FrozenInstanceError, match=field):
            setattr(record, field, getattr(record, field))
        assert "__frozen__" not in cfg.to_dict()[name]


@pytest.mark.parametrize("extra_dims", [0, 2])
def test_env_action_is_the_robot_layout_plus_the_programs_own_dims(extra_dims):
    @configclass
    class ExtraActionProgramCfg(MinimalProgramCfg):
        def non_robot_action_dim(self) -> int:
            return extra_dims

    cfg = resolve_presets(ExtraActionProgramCfg())
    profile = RobotProfile(cfg.profile_cfg)
    profile.load_urdf()
    # MinimalProgramCfg names no PROGRAM: construction stops at build_program, before Kit.
    with pytest.raises(ValueError, match="declares no PROGRAM"):
        DexProgramEnv(cfg)
    assert cfg.action_space == create_action_layout(profile).total_dim + extra_dims


def test_frozen_cfg_still_accepts_construction_and_runtime_writes():
    cfg = MinimalProgramCfg()
    freeze(cfg)
    cfg.seed = 3
    cfg.num_rerenders_on_reset = 1
    cfg.action_space = 23
    cfg.observation_space = 209
    cfg.state_space = 0
    assemble_runtime_cfg(cfg)
    assert cfg.adr_cfg_dict["num_increments"] == 50


# ── assemble_runtime_cfg ────────────────────────────────────────────────────


def test_assemble_builds_the_declared_terms_and_the_adr_dict():
    cfg = MinimalProgramCfg()
    assemble_runtime_cfg(cfg)
    # The robot's terms come first, then the object's.
    assert list(vars(cfg.events)) == [
        "robot_physics_material",
        "object_physics_material",
        "object_scale_mass",
    ]
    term = cfg.events.robot_physics_material
    assert term.func == CURRENT_RANGE_MATERIAL
    assert term.mode == "reset"
    assert term.params == {
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
        "static_friction_range": (1.0, 1.0),
        "dynamic_friction_range": (1.0, 1.0),
        "restitution_range": (1.0, 1.0),
        "num_buckets": 250,
    }
    assert cfg.adr_cfg_dict == {"num_increments": 50, **cfg.physics_adr_ranges}
    assert "deploy_build" not in vars(cfg)
    assert "table_pose_override" not in vars(cfg)


def test_assemble_is_idempotent():
    cfg = MinimalProgramCfg()
    assemble_runtime_cfg(cfg)
    first = (dict(vars(cfg.events)), dict(cfg.adr_cfg_dict))
    assemble_runtime_cfg(cfg)
    assert (vars(cfg.events), cfg.adr_cfg_dict) == first


def test_assemble_leaves_the_hosts_declared_membership_alone():
    cfg = MinimalProgramCfg()
    membership = DeployBuild("sim", ["articulation"])
    cfg.deploy_build = membership
    assemble_runtime_cfg(cfg)
    assert cfg.deploy_build is membership


def test_assemble_leaves_the_hosts_declared_table_pose_alone():
    # The sim plant declares the cell's table pose on the cfg before it
    # builds; assembling runtime fields must not clear it.
    cfg = MinimalProgramCfg()
    cfg.table_pose_override = [[0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]
    assemble_runtime_cfg(cfg)
    assert cfg.table_pose_override == [[0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]


# ── resolve_adr_start ───────────────────────────────────────────────────────


def test_resolve_adr_start_none_keeps_the_cfgs_own_start():
    cfg = MinimalProgramCfg()
    cfg.starting_adr_increments = 7
    assert resolve_adr_start(cfg, None) == 7
    assert cfg.starting_adr_increments == 7
    assert cfg.enable_adr_advancement is True


def test_resolve_adr_start_pins_to_the_checkpoint_level():
    cfg = MinimalProgramCfg()
    assert resolve_adr_start(cfg, 19) == 19
    assert cfg.starting_adr_increments == 19
    assert cfg.enable_adr_advancement is False


@pytest.mark.parametrize("ckpt_start", [-1, 51])
def test_resolve_adr_start_rejects_a_level_outside_the_curriculum(ckpt_start):
    cfg = MinimalProgramCfg()
    with pytest.raises(ValueError, match="0..50"):
        resolve_adr_start(cfg, ckpt_start)
    assert cfg.starting_adr_increments == 0
    assert cfg.enable_adr_advancement is True


# ── the max-ADR pin ─────────────────────────────────────────────────────────


def test_the_retired_distillation_flag_fails_loud():
    cfg = MinimalProgramCfg()
    with pytest.raises(AttributeError, match="declares no field 'distillation'"):
        cfg.distillation = True


def test_a_set_pin_flag_starts_at_max_and_leaves_advancement_alone():
    cfg = MinimalProgramCfg()
    cfg.start_at_max_adr = True
    assert resolve_adr_start(cfg, None) == 50
    assert cfg.starting_adr_increments == 50
    assert cfg.enable_adr_advancement is True


def test_a_set_pin_flag_lifts_the_checkpoint_start_to_max_and_still_freezes():
    cfg = MinimalProgramCfg()
    cfg.start_at_max_adr = True
    assert resolve_adr_start(cfg, 19) == 50
    assert cfg.starting_adr_increments == 50
    assert cfg.enable_adr_advancement is False


def test_a_set_pin_flag_does_not_skip_the_checkpoint_range_check():
    cfg = MinimalProgramCfg()
    cfg.start_at_max_adr = True
    with pytest.raises(ValueError, match="outside this env's curriculum 0..50"):
        resolve_adr_start(cfg, 60)
    assert cfg.starting_adr_increments == 0
    assert cfg.enable_adr_advancement is True


def test_assemble_applies_the_flag_pin_at_build():
    # The deploy-sim plant sets the flag after construction and the build is
    # where they take effect — a numeric start set beside a flag loses, as it
    # did against the lift cfg's own runtime assembly.
    cfg = MinimalProgramCfg()
    cfg.start_at_max_adr = True
    cfg.starting_adr_increments = 7
    assemble_runtime_cfg(cfg)
    assert cfg.starting_adr_increments == 50
    assert cfg.enable_adr_advancement is True


def test_flag_pin_rerun_on_a_frozen_cfg_is_not_a_write():
    cfg = MinimalProgramCfg()
    cfg.start_at_max_adr = True
    resolve_adr_start(cfg, None)
    freeze(cfg)
    assemble_runtime_cfg(cfg)
    assert cfg.starting_adr_increments == 50


def test_validate_settles_the_flag_pin_so_the_record_and_the_frozen_build_agree():
    # The host's order: the flag lands (an env override), validate, dump the
    # record, freeze, gym.make → build_program. The record must carry the start the run begins at, and
    # the build's re-run must find nothing to write on the frozen cfg.
    cfg = MinimalProgramCfg()
    cfg.start_at_max_adr = True
    validate_program_cfg(cfg)
    assert cfg.to_dict()["starting_adr_increments"] == 50
    freeze(cfg)
    assemble_runtime_cfg(cfg)
    assert cfg.starting_adr_increments == 50
    assert cfg.enable_adr_advancement is True


def test_a_checkpoint_pinned_student_survives_validate_freeze_and_build():
    cfg = MinimalProgramCfg()
    resolve_adr_start(cfg, 19)
    validate_program_cfg(cfg)
    freeze(cfg)
    assemble_runtime_cfg(cfg)
    assert cfg.starting_adr_increments == 19
    assert cfg.enable_adr_advancement is False


def test_validate_range_checks_the_start_the_pin_settled():
    # An out-of-range declared start is a problem on its own …
    cfg = MinimalProgramCfg()
    cfg.starting_adr_increments = 60
    with pytest.raises(ValueError, match="starting_adr_increments=60"):
        validate_program_cfg(cfg)
    # … and moot beside a flag: the pin replaces it before the check, as the
    # lift cfg's own runtime assembly did.
    cfg.start_at_max_adr = True
    validate_program_cfg(cfg)
    assert cfg.starting_adr_increments == 50


# ── undeclared writes ───────────────────────────────────────────────────────


def test_a_write_to_an_undeclared_name_raises():
    cfg = MinimalProgramCfg()
    with pytest.raises(AttributeError, match="declares no field 'x_width'"):
        cfg.x_width = 0.5
    assert "x_width" not in cfg.to_dict()


def test_host_writes_to_declared_methods_and_runtime_fields_are_accepted():
    cfg = MinimalProgramCfg()
    cfg.table_pose_override = [[0.0] * 7]  # a runtime field
    cfg.seed = 42  # DirectRLEnv.__init__
    assert cfg.seed == 42


# ── validation of degenerate curriculum tables ──────────────────────────────


def test_validate_reports_curriculum_groups_that_are_not_mappings():
    cfg = MinimalProgramCfg()
    cfg.adr_custom_cfg_dict = {"reward_weights": None}
    cfg.static_params_dict = ["reward_weights"]
    cfg.physics_adr_ranges = {"object_scale_mass": None}
    with pytest.raises(ValueError) as info:
        validate_program_cfg(cfg)
    message = str(info.value)
    assert "adr_custom_cfg_dict.reward_weights=None: must be a mapping" in message
    assert "static_params_dict=['reward_weights']: must be a mapping" in message
    assert "physics_adr_ranges.object_scale_mass=None: must be a mapping" in message


# ── what every host reads before the env exists ─────────────────────────────


@configclass
class _NoRenderer(MinimalProgramCfg):
    renderer_cfg: DextrahRendererCfg = MISSING


@configclass
class _NoSimDt(MinimalProgramCfg):
    sim_dt: float = MISSING


@pytest.mark.parametrize(
    ("cfg_class", "field"), [(_NoRenderer, "renderer_cfg"), (_NoSimDt, "sim_dt")]
)
def test_a_task_that_omits_a_hosts_pre_env_read_fails_validation(cfg_class, field):
    # The launcher reads renderer_cfg.renderer_type to decide whether Kit is
    # needed and the dex-rl host writes sim_dt into the deployment manifest;
    # a task that omits either fails here, not inside the launcher.
    with pytest.raises(ValueError, match=field):
        validate_program_cfg(cfg_class())


def test_validate_holds_sim_dt_to_sim_dt_on_every_task():
    cfg = MinimalProgramCfg()
    cfg.sim_dt = 2 * cfg.sim.dt
    with pytest.raises(ValueError, match=r"sim_dt=.* disagrees with sim\.dt="):
        validate_program_cfg(cfg)
