"""env.* override keys must name declared cfg fields (train-time gate).

The deleted-knob class this pins: `env.fabric_decimation=4` or
`env.use_gravity_annealing=true` on a program recipe registered with no
error and trained at the hardcoded values — the exact "silently wrong
config costs GPU-days" case.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

import dextrah.envs
from dextrah.compat import configclass
from dextrah.compat.isaaclab_cfg import PresetCfg, resolve_presets
from dextrah.training.env_overrides import (
    env_override_key_problems,
    validate_env_override_keys,
)
from tests.recipe_paths import recipe_path

TASK = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"


@pytest.fixture(scope="module")
def cfg():
    import gymnasium as gym

    dextrah.envs.register_task(TASK)
    return resolve_presets(gym.spec(TASK).kwargs["env_cfg_entry_point"]())


def test_declared_fields_pass(cfg):
    assert (
        env_override_key_problems(
            cfg,
            [
                "env.goal.tolerance=0.2",
                "env.scene.num_envs=8",
                "env.starting_adr_increments=10",
            ],
        )
        == []
    )


def test_deleted_knobs_fail(cfg):
    problems = env_override_key_problems(
        cfg,
        [
            "env.fabric_decimation=4",
            "env.use_gravity_annealing=true",
            "env.visualize_fabric_collision_geometry=true",
        ],
    )
    assert len(problems) == 3


def test_nested_dict_keys_checked(cfg):
    good = "env.adr_custom_cfg_dict.fabric_params.damping_gain=[5.0,10.0]"
    typo = "env.adr_custom_cfg_dict.fabric_params.dampin_gain=[5.0,10.0]"
    assert env_override_key_problems(cfg, [good]) == []
    problems = env_override_key_problems(cfg, [typo])
    assert problems and "dampin_gain" in problems[0]


def test_structural_fields_are_refused_whole_but_their_own_fields_walk(cfg):
    problems = env_override_key_problems(
        cfg,
        [
            "env.profile_cfg={}",
            "env.robot_cfg={}",
            "env.PROGRAM=lift",
        ],
    )
    assert len(problems) == 3
    assert all("is structural" in problem for problem in problems)
    # Robot tuning remains a leaf override without replacing structural configs.
    assert (
        env_override_key_problems(
            cfg,
            [
                "env.profile_cfg.action_mode=cspace",
                "env.robot_cfg.actuators.kuka_allegro_actuators.armature=0.0",
            ],
        )
        == []
    )
    problems = env_override_key_problems(
        cfg,
        [
            "env.robot_cfg.actuators.kuka_allegro_actuators.armatur=0.0",
        ],
    )
    assert len(problems) == 1 and "declares no field 'armatur'" in problems[0]


def test_structural_data_members_are_refused_at_any_depth(cfg):
    # The program name is a string without fields of its own, so a path into
    # it is the structural refusal — not a walk error naming a character.
    problems = env_override_key_problems(cfg, ["env.PROGRAM.0=l"])
    assert len(problems) == 1
    assert all("is structural" in problem for problem in problems)
    assert all("no fields of its own" in problem for problem in problems)


def test_camera_knobs_stay_overridable_on_the_distill_cfg(cfg):
    # Camera streams expose the mask threshold used by background augmentation.
    assert (
        env_override_key_problems(
            cfg,
            [
                "env.cameras.left.mask.threshold_m=1.5",
                "env.cameras.left.img_width=320",
            ],
        )
        == []
    )
    problems = env_override_key_problems(cfg, ["env.cameras.left.mask.treshold_m=1.5"])
    assert problems and "declares no field 'treshold_m'" in problems[0]


def test_the_adr_patience_and_its_timing_inputs_are_run_knobs(cfg):
    assert (
        env_override_key_problems(
            cfg,
            [
                "env.min_steps_for_dr_change=1000",
                "env.episode_length_s=20.0",
                "env.decimation=2",
                "env.sim.dt=0.008333333333333333",
            ],
        )
        == []
    )


def test_validate_refuses_a_structural_override_at_launch():
    dextrah.envs.register_task(TASK)
    with pytest.raises(ValueError, match="profile_cfg is structural"):
        validate_env_override_keys(
            TASK,
            "env_cfg_entry_point",
            [
                "env.profile_cfg={}",
            ],
        )


def test_non_env_tokens_ignored(cfg):
    assert (
        env_override_key_problems(
            cfg,
            [
                "algo_cfg.minibatch_size=5",
                "presets=eval",
                "env=whatever",  # whole-group override, not a dotted key
                "not_an_override",
            ],
        )
        == []
    )


def test_validate_raises_with_all_problems():
    dextrah.envs.register_task(TASK)
    with pytest.raises(ValueError, match="fabric_decimation.*\n.*use_gravity_annealing"):
        validate_env_override_keys(
            TASK,
            "env_cfg_entry_point",
            [
                "env.fabric_decimation=4",
                "env.use_gravity_annealing=true",
            ],
        )


def test_agent_entry_point_fails_loud():
    """Regression (found by the first program recipe with env.*
    overrides): passing a per-mode AGENT entry point (a yaml-path
    string) must raise the explanatory TypeError, not the opaque
    \"'str' object is not callable\"."""
    dextrah.envs.register_task(TASK)
    with pytest.raises(TypeError, match="env_cfg_entry_point"):
        validate_env_override_keys(
            TASK,
            "dex_rl_dagger_entry_point_cfg",
            [
                "env.goal.tolerance=0.2",
            ],
        )


@pytest.mark.parametrize("robot", ["kuka_allegro", "rizon_sharpa"])
@pytest.mark.parametrize("physics", ["physx", "newton_mjwarp"])
def test_stereo_recipe_env_keys_match_the_selected_physics(robot, physics):
    """Ordinary stereo recipes compose and finalize with only a physics choice."""
    import sys
    from unittest.mock import patch

    from isaaclab_tasks.utils.hydra import resolve_task_config

    from dextrah.deployment.artifacts import is_env_hydra_arg
    from dextrah.training.launch import load_recipe, render_hydra_args

    recipe = load_recipe(recipe_path(f"{robot}_lift_distill_stereo.yaml"))
    task = str(recipe.cli_args["task"])
    dextrah.envs.register_task(task)

    env_args = [arg for arg in render_hydra_args(recipe.hydra_args) if is_env_hydra_arg(arg)]
    overrides = [*env_args, f"physics={physics}"]
    validate_env_override_keys(task, "env_cfg_entry_point", overrides)
    with patch.object(sys, "argv", ["test", *overrides]):
        cfg, _ = resolve_task_config(task, "")
    dextrah.envs.finalize_env_cfg(cfg)
    from dextrah.physics.backend import physics_backend

    assert physics_backend(cfg.sim.physics).value == ("physx" if physics == "physx" else "newton")
    assert cfg.objects.spawn_per_env is False
    assert set(cfg.cameras) == {"left", "right"}


@pytest.mark.parametrize(
    "selector",
    [
        "env.renderer_cfg=newton_renderer",
        "renderer=newton_renderer",
        "presets=newton_renderer",
    ],
)
def test_newton_camera_capture_override_uses_selected_renderer(selector):
    dextrah.envs.register_task(TASK)
    validate_env_override_keys(
        TASK,
        "env_cfg_entry_point",
        [
            selector,
            "env.renderer_cfg.use_cuda_graph=true",
        ],
    )
    with pytest.raises(ValueError, match="use_cuda_grap"):
        validate_env_override_keys(
            TASK,
            "env_cfg_entry_point",
            [
                selector,
                "env.renderer_cfg.use_cuda_grap=true",
            ],
        )


def test_renderer_path_selection_overrides_global_preset_and_last_path_wins():
    dextrah.envs.register_task(TASK)
    for tokens in [
        ["presets=rtx", "env.renderer_cfg=newton_renderer"],
        ["env.renderer_cfg=newton_renderer", "presets=rtx"],
        ["env.renderer_cfg=rtx", "env.renderer_cfg=newton_renderer"],
    ]:
        validate_env_override_keys(
            TASK,
            "env_cfg_entry_point",
            [
                *tokens,
                "env.renderer_cfg.use_cuda_graph=true",
            ],
        )
    for tokens in [
        [],
        ["env.renderer_cfg=newton_renderer", "env.renderer_cfg=rtx"],
    ]:
        with pytest.raises(ValueError, match="use_cuda_graph"):
            validate_env_override_keys(
                TASK,
                "env_cfg_entry_point",
                [
                    *tokens,
                    "env.renderer_cfg.use_cuda_graph=true",
                ],
            )


def test_unknown_renderer_preset_is_rejected_before_nested_override():
    dextrah.envs.register_task(TASK)
    with pytest.raises(ValueError, match="Unknown preset 'newton_rendreer' for env.renderer_cfg"):
        validate_env_override_keys(
            TASK,
            "env_cfg_entry_point",
            [
                "env.renderer_cfg=newton_rendreer",
                "env.renderer_cfg.use_cuda_graph=true",
            ],
        )


@pytest.mark.parametrize("selector", ["physics", "env.sim.physics"])
def test_physics_selector_controls_nested_override_validation(selector: str) -> None:
    task = TASK
    dextrah.envs.register_task(task)
    validate_env_override_keys(
        task,
        "env_cfg_entry_point",
        [
            f"{selector}=newton_mjwarp",
            "env.sim.physics.solver_cfg.njmax=1000",
        ],
    )
    with pytest.raises(ValueError, match="solver_cfg"):
        validate_env_override_keys(
            task,
            "env_cfg_entry_point",
            [
                f"{selector}=physx",
                "env.sim.physics.solver_cfg.njmax=1000",
            ],
        )


@pytest.mark.parametrize("physics", ["physx", "newton_mjwarp"])
def test_last_explicit_physics_selection_controls_nested_override_validation(physics: str) -> None:
    dextrah.envs.register_task(TASK)
    other = "physx" if physics == "newton_mjwarp" else "newton_mjwarp"
    overrides = [
        f"env.sim.physics={other}",
        f"env.sim.physics={physics}",
        "env.sim.physics.solver_cfg.njmax=1000",
    ]
    if physics == "newton_mjwarp":
        validate_env_override_keys(TASK, "env_cfg_entry_point", overrides)
    else:
        with pytest.raises(ValueError, match="solver_cfg"):
            validate_env_override_keys(TASK, "env_cfg_entry_point", overrides)


def test_legacy_explicit_renderer_alias_uses_class_priority_leaf():
    dextrah.envs.register_task(TASK)
    validate_env_override_keys(
        TASK,
        "env_cfg_entry_point",
        [
            "presets=newton_renderer",
            "env.renderer_cfg=isaacsim_rtx_renderer",
            "env.renderer_cfg.global_settings.antialiasing_mode=DLAA",
        ],
    )


def test_explicit_preset_accepts_class_only_and_none_leaves(monkeypatch):
    import gymnasium as gym

    @configclass
    class Choices(PresetCfg):
        default: SimpleNamespace = SimpleNamespace(value=1)
        empty: object = None

    Choices.class_only = SimpleNamespace(selected_field=2)
    Choices.ovrtx = SimpleNamespace(alias_field=3)
    Choices.ovrtx_renderer = SimpleNamespace(shadow_field=4)

    @dataclass
    class EnvCfg:
        choice: Choices = field(default_factory=Choices)

    monkeypatch.setattr(
        gym, "spec", lambda _task: SimpleNamespace(kwargs={"env_cfg_entry_point": EnvCfg})
    )
    validate_env_override_keys(
        "synthetic",
        "env_cfg_entry_point",
        [
            "env.choice=class_only",
            "env.choice.selected_field=3",
        ],
    )
    validate_env_override_keys(
        "synthetic",
        "env_cfg_entry_point",
        [
            "env.choice=empty",
        ],
    )
    validate_env_override_keys(
        "synthetic",
        "env_cfg_entry_point",
        [
            "env.choice=ovrtx_renderer",
            "env.choice.shadow_field=5",
        ],
    )
    with pytest.raises(ValueError, match="selected_field"):
        validate_env_override_keys(
            "synthetic",
            "env_cfg_entry_point",
            [
                "env.choice=empty",
                "env.choice.selected_field=3",
            ],
        )


def test_nested_explicit_preset_is_selected_before_descendants_resolve(monkeypatch):
    import gymnasium as gym

    @configclass
    class Inner(PresetCfg):
        default: SimpleNamespace = SimpleNamespace(default_field=1)
        alt: SimpleNamespace = SimpleNamespace(selected_field=2)

    @dataclass
    class OuterLeaf:
        inner: Inner = field(default_factory=Inner)

    @configclass
    class Outer(PresetCfg):
        default: OuterLeaf = OuterLeaf()
        other: OuterLeaf = OuterLeaf()

    @dataclass
    class EnvCfg:
        outer: Outer = field(default_factory=Outer)

    monkeypatch.setattr(
        gym, "spec", lambda _task: SimpleNamespace(kwargs={"env_cfg_entry_point": EnvCfg})
    )
    validate_env_override_keys(
        "synthetic",
        "env_cfg_entry_point",
        [
            "presets=other",
            "env.outer.inner=alt",
            "env.outer.inner.selected_field=3",
        ],
    )
    with pytest.raises(ValueError, match="default_field"):
        validate_env_override_keys(
            "synthetic",
            "env_cfg_entry_point",
            [
                "env.outer.inner=alt",
                "env.outer.inner.default_field=3",
            ],
        )
