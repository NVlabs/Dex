"""Every ``configs/train/`` recipe against its agent yaml and task cfg.

A program recipe carries only what the run changes: a ``wandb_project`` every launch
states (``???``), and ``hydra_args`` whose every key
the agent yaml or the task cfg already spells with a default the override moves — a
recipe never introduces a key. Overrides are judged as the dex-rl host receives
them — rendered by the launcher and parsed back by ``load_dex_rl_cfg`` — not as
the recipe file's raw Python values: PyYAML reads ``1e-4`` as a string, dex-rl's
int → float → yaml parse makes it a float.

The directory checks are generic over every recipe in ``configs/train/`` and walk every
stage of a chain; the layout pins name every recipe stage (``KA_PINS``, ``RS_PINS``,
``DROID_PINS``), and a DAgger stage's ``obs_groups.teacher`` mirrors the policy channels of
the teacher it imitates.

A ``physics`` key is the preset selector, not an agent key: it names a non-default
``DextrahPhysicsCfg`` preset, and the stage's ``env.*`` keys are walked on the task cfg that
preset resolves. Each Newton twin (``NEWTON_TWINS``) is its PhysX twin plus the selector, an
explicit Newton contact block (``CONTACT_KEYS``), stated even at the preset's values, and the
narrow phase's triangle-pair capacity (``CAPACITY_KEY``), which the leaf leaves unset, and
nothing else.
"""

from collections.abc import Iterator
from dataclasses import MISSING
from functools import lru_cache
from pathlib import Path

import dex_rl  # noqa: F401 — registers the dexrl: include scheme
import gymnasium as gym
import pytest
from dex_rl.utils.dex_rl_cfg import apply_overrides, load_dex_rl_cfg
from neural_blocks.utils.yaml_load import load_yaml
from omegaconf import OmegaConf

import dextrah.envs
from dextrah.assets.tree_paths import RIZON_SHARPA_TACTILE_TREE
from dextrah.assets.trees import fabrics_tree_pins, run_trees
from dextrah.compat.isaaclab_cfg import resolve_presets
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, sidecar_path
from dextrah.envs.droid.lift.obs_layouts import DROID_LIFT_STUDENT, DROID_LIFT_TEACHER
from dextrah.envs.kuka_allegro.cspace_reposing.obs_layouts import (
    KA_REPOSING_TEACHER,
)
from dextrah.envs.kuka_allegro.insertion.fmb.obs_layouts import (
    KA_FMB_BC,
    KA_FMB_TEACHER,
    KA_FMB_VISION_STUDENT,
)
from dextrah.envs.kuka_allegro.lift.obs_layouts import (
    KA_LIFT_STUDENT,
    KA_LIFT_TEACHER,
)
from dextrah.envs.physics_cfg import DextrahPhysicsCfg
from dextrah.envs.program_env_cfg import ProgramEnvCfg, validate_program_cfg
from dextrah.envs.rizon_sharpa.clutter_lift.obs_layouts import (
    LAYOUT_NUM_OBJECTS,
    rs_clutter_teacher,
    rs_fixed_camera_clutter_student,
    rs_foveated_clutter_student,
    rs_tactile_fixed_camera_clutter_student,
    rs_tactile_foveated_clutter_student,
)
from dextrah.envs.rizon_sharpa.cspace_reposing.obs_layouts import (
    RS_REPOSING_TEACHER,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.obs_layouts import (
    RS_FMB_VISION_STUDENT,
    RS_FMB_VISUOTACTILE_STUDENT,
)
from dextrah.envs.rizon_sharpa.insertion.obs_layouts import RS_FMB_BC, RS_FMB_TEACHER
from dextrah.envs.rizon_sharpa.lift.obs_layouts import RS_LIFT_TEACHER, rs_lift_student
from dextrah.newton.physics_cfg import DextrahMJWarpCfg
from dextrah.training.dex_rl_simulation import authored_env_keys
from dextrah.training.env_overrides import env_override_key_problems
from dextrah.training.launch import (
    RECIPE_DIR,
    REPO_ROOT,
    Recipe,
    Stage,
    load_recipe,
    render_hydra_args,
)
from dextrah.training.required_values import REQUIRED_MARKER
from dextrah.training.teacher_adr import ADR_START_OVERRIDE, pin_student_adr
from tests.recipe_paths import recipe_path

RECIPES = sorted(RECIPE_DIR.rglob("*.yaml"))


def _recipe_id(path: Path) -> str:
    return str(path.relative_to(RECIPE_DIR).with_suffix(""))


# Every recipe stage, by its label (``<stem>``, or ``<stem>:<stage>`` in a chain): the
# task, the layout its agent yaml mirrors and, for a DAgger stage, the teacher policy layout
# it imitates as ``obs_groups.teacher`` (None for a PPO teacher).
#
# The Kuka-Allegro pose_pca lift teacher emits 11-D actions, as its student does.
# The reposing PBT population trains the reposing teacher.
KA_TEACHER_STEM = "kuka_allegro_lift_teacher"
KA_PINS = {
    KA_TEACHER_STEM: ("Dextrah-KukaAllegro-Pose-Lift-Program", KA_LIFT_TEACHER, None),
    "kuka_allegro_lift_distill_stereo": (
        "Dextrah-KukaAllegro-Pose-Lift-Distill-Program",
        KA_LIFT_STUDENT,
        KA_LIFT_TEACHER.roles["policy"],
    ),
    **{
        f"kuka_allegro_lift_{algorithm}": (
            "Dextrah-KukaAllegro-Pose-Lift-Program",
            KA_LIFT_TEACHER,
            None,
        )
        for algorithm in ("sac", "td3", "ppo_rnd_unshaped", "sac_rnd_unshaped", "td3_rnd_unshaped")
    },
    "kuka_allegro_insertion_distill_posttrain_fmb_vision": (
        "Dextrah-KukaAllegro-Cspace-FMB-Distill-Vision-Program",
        KA_FMB_VISION_STUDENT,
        KA_FMB_TEACHER.roles["policy"],
    ),
    "kuka_allegro_insertion_posttrain_fmb:bc": (
        "Dextrah-KukaAllegro-Cspace-FMB-BC-Program",
        KA_FMB_BC,
        KA_REPOSING_TEACHER.roles["policy"],
    ),
    "kuka_allegro_insertion_posttrain_fmb:ppo": (
        "Dextrah-KukaAllegro-Cspace-FMB-Program",
        KA_FMB_TEACHER,
        None,
    ),
    "kuka_allegro_reposing_pretrain_pbt": (
        "Dextrah-KukaAllegro-Cspace-Reposing-Gravity-Anneal-Program",
        KA_REPOSING_TEACHER,
        None,
    ),
}
# The Rizon-Sharpa lift recipes: the RS teacher's 273/314 channel order
# (src/dextrah/envs/rizon_sharpa/lift/obs_layouts.py) and its stereo vision student (two images +
# the 260 state columns). The
# insertion post-training chains and FMB students: every chain trains the FMB teacher's
# tables on its task, its BC stage first training that policy on the task's BC base against
# the converted reposing teacher's policy channels, and both students imitate the FMB teacher
# from scratch. The RS reposing PBT recipes train the trimmed reposing teacher.
RS_PINS = {
    "rizon_sharpa_lift_teacher": ("Dextrah-RizonSharpa-Lift-Program", RS_LIFT_TEACHER, None),
    # The clutter lift's state teacher and its two camera tasks, each trained with PPO.
    "rizon_sharpa_clutter_lift_teacher": (
        "Dextrah-RizonSharpa-ClutterLift-Program",
        rs_clutter_teacher(LAYOUT_NUM_OBJECTS),
        None,
    ),
    "rizon_sharpa_clutter_lift_foveated_ppo": (
        "Dextrah-RizonSharpa-FoveatedClutterLift-Program",
        rs_foveated_clutter_student(LAYOUT_NUM_OBJECTS),
        None,
    ),
    "rizon_sharpa_clutter_lift_fixed_camera_ppo": (
        "Dextrah-RizonSharpa-FixedCameraClutterLift-Program",
        rs_fixed_camera_clutter_student(LAYOUT_NUM_OBJECTS),
        None,
    ),
    "rizon_sharpa_clutter_lift_tactile_foveated_ppo": (
        "Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program",
        rs_tactile_foveated_clutter_student(LAYOUT_NUM_OBJECTS),
        None,
    ),
    "rizon_sharpa_clutter_lift_tactile_fixed_camera_ppo": (
        "Dextrah-RizonSharpa-TactileFixedCameraClutterLift-Program",
        rs_tactile_fixed_camera_clutter_student(LAYOUT_NUM_OBJECTS),
        None,
    ),
    "rizon_sharpa_lift_distill_stereo": (
        "Dextrah-RizonSharpa-Lift-Distill-Program",
        rs_lift_student(("left", "right")),
        RS_LIFT_TEACHER.roles["policy"],
    ),
    **{
        f"rizon_sharpa_insertion_posttrain_{variant}:{stage}": pin
        for variant, task in (
            ("fmb", "FMB"),
            ("bookshelf_shoe", "BookshelfShoe"),
            ("lw_test_tube", "LWTestTube"),
            ("motor_rotor_insertion", "MotorRotorInsertion"),
            ("plug_socket", "PlugSocket"),
        )
        for stage, pin in (
            (
                "bc",
                (
                    f"Dextrah-RizonSharpa-Cspace-{task}-BC-Program",
                    RS_FMB_BC,
                    RS_REPOSING_TEACHER.roles["policy"],
                ),
            ),
            ("ppo", (f"Dextrah-RizonSharpa-Cspace-{task}-Program", RS_FMB_TEACHER, None)),
        )
    },
    "rizon_sharpa_insertion_distill_posttrain_fmb_vision": (
        "Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program",
        RS_FMB_VISION_STUDENT,
        RS_FMB_TEACHER.roles["policy"],
    ),
    "rizon_sharpa_insertion_distill_posttrain_fmb_visuotactile": (
        "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program",
        RS_FMB_VISUOTACTILE_STUDENT,
        RS_FMB_TEACHER.roles["policy"],
    ),
    "rizon_sharpa_reposing_pretrain_pbt": (
        "Dextrah-RizonSharpa-Cspace-Reposing-Gravity-Anneal-Program",
        RS_REPOSING_TEACHER,
        None,
    ),
}
# The Droid FR3 lift recipes: the Droid lift teacher and its stereo student on the Droid
# column order (src/dextrah/envs/droid/lift/obs_layouts.py), the student imitating the teacher.
DROID_PINS = {
    "droid_lift_teacher": ("Dextrah-Droid-Lift", DROID_LIFT_TEACHER, None),
    "droid_lift_distill_stereo": (
        "Dextrah-Droid-Lift-Distill",
        DROID_LIFT_STUDENT,
        DROID_LIFT_TEACHER.roles["policy"],
    ),
}
# The program-env Newton twins: ``<PhysX twin stem>_newton`` selects Newton MJWarp and states
# its contact block, the starting point the Newton parity experiment qualifies and tunes.
# Vision students take their teacher twins' contact. The KA FMB teacher uses the RS
# reposing 5 ms bundle, stiffer than its own KA reposing teacher's preset contact.
NEWTON = "newton_mjwarp"
NEWTON_SUFFIX = "_newton"
CONTACT_KEYS = (
    "env.sim.physics.default_shape_cfg.ke",
    "env.sim.physics.default_shape_cfg.kd",
    "env.sim.physics.collision_decimation",
)
# Sized per stage from the scene's measured peak at the stage's env count.
CAPACITY_KEY = "env.sim.physics.collision_cfg.max_triangle_pairs"
NEWTON_KEYS = (*CONTACT_KEYS, CAPACITY_KEY)
RS_REPOSING_TWINS = ("rizon_sharpa_reposing_pretrain_pbt",)
NEWTON_TWINS = (
    "kuka_allegro_lift_teacher",
    "kuka_allegro_lift_distill_stereo",
    "rizon_sharpa_lift_teacher",
    "rizon_sharpa_lift_distill_stereo",
    "kuka_allegro_insertion_posttrain_fmb",
    "kuka_allegro_insertion_distill_posttrain_fmb_vision",
    "rizon_sharpa_insertion_posttrain_fmb",
    "rizon_sharpa_insertion_posttrain_bookshelf_shoe",
    "rizon_sharpa_insertion_posttrain_lw_test_tube",
    "rizon_sharpa_insertion_posttrain_motor_rotor_insertion",
    "rizon_sharpa_insertion_posttrain_plug_socket",
    "rizon_sharpa_insertion_distill_posttrain_fmb_vision",
    "kuka_allegro_reposing_pretrain_pbt",
    *RS_REPOSING_TWINS,
)
PINS = {**KA_PINS, **RS_PINS, **DROID_PINS}
# A Newton twin's stages train what its PhysX twin's train.
PINS |= {
    f"{stem}{NEWTON_SUFFIX}{sep}{stage}": pin
    for label, pin in PINS.items()
    for stem, sep, stage in [label.partition(":")]
    if stem in NEWTON_TWINS
}
TEACHER_CONTACT = {
    "kuka_allegro_lift_distill_stereo": "kuka_allegro_lift_teacher",
    "rizon_sharpa_lift_distill_stereo": "rizon_sharpa_lift_teacher",
    "kuka_allegro_insertion_distill_posttrain_fmb_vision": "kuka_allegro_insertion_posttrain_fmb",
    "rizon_sharpa_insertion_posttrain_fmb": "rizon_sharpa_reposing_pretrain_pbt",
    **{
        f"rizon_sharpa_insertion_posttrain_{variant}": "rizon_sharpa_reposing_pretrain_pbt"
        for variant in ("bookshelf_shoe", "lw_test_tube", "motor_rotor_insertion", "plug_socket")
    },
    # Representative of the shared RS post-training contact bundle, not a checkpoint pin.
    "rizon_sharpa_insertion_distill_posttrain_fmb_vision": "rizon_sharpa_insertion_posttrain_fmb",
}
LIFT_VISION_STUDENTS = (
    "kuka_allegro_lift_distill_stereo",
    "rizon_sharpa_lift_distill_stereo",
)


def _recipe(path: Path) -> Recipe:
    return load_recipe(str(path))


def _stages(path: Path) -> Iterator[tuple[Stage, str]]:
    """Each stage of the recipe with the label its failures carry."""
    for stage in _recipe(path).stages:
        label = path.stem
        yield stage, label if stage.name is None else f"{label}:{stage.name}"


PHYSICS_SELECTOR = "physics"


def _physics(stage: Stage) -> tuple[str, ...]:
    """The preset the stage selects, as the host resolves it: none (the default) or one."""
    return tuple(value for key, value in stage.hydra_args.items() if key == PHYSICS_SELECTOR)


@lru_cache(maxsize=None)
def _task_cfg(task: str, physics: tuple[str, ...] = ()) -> object:
    dextrah.envs.register_task(task)
    return resolve_presets(gym.spec(task).kwargs["env_cfg_entry_point"](), selected=physics)


def _pristine_agent_yaml(stage: Stage) -> dict:
    return load_yaml(str(REPO_ROOT / stage.cli_args["config_path"]))


def _effective_agent_cfg(stage: Stage) -> dict:
    """The agent cfg as scripts/rl/train.py loads it: the yaml plus the recipe's
    rendered overrides, parsed by dex-rl's own override pass (``env.*`` tokens are
    recorded under ``env``)."""
    return load_dex_rl_cfg(
        config_path=str(REPO_ROOT / stage.cli_args["config_path"]),
        algorithm=stage.cli_args["algorithm"],
        extra_args=render_hydra_args(stage.hydra_args),
    )


def _walk(mapping: dict, dotted: str) -> object:
    """The value at ``dotted`` in a nested mapping; KeyError names the missing prefix."""
    node: object = mapping
    trail: list[str] = []
    for part in dotted.split("."):
        trail.append(part)
        if not isinstance(node, dict) or part not in node:
            raise KeyError(".".join(trail))
        node = node[part]
    return node


def _attr_walk(cfg: object, dotted: str) -> object:
    """The value at ``dotted`` (``env.`` stripped) on a task cfg, the way
    ``env_override_key_problems`` descends it."""
    node = cfg
    for part in dotted.split(".")[1:]:
        node = node[part] if isinstance(node, dict) else getattr(node, part)
    return node


def _overrides(stage: Stage, where: str, *, env: bool) -> list[tuple[str, object]]:
    """The stage's ``env.*`` (or non-env) ``hydra_args`` as ``key, value`` pairs. An
    add (``+``) or delete (``~``) override introduces or removes a key — never in a
    recipe. The physics selector is neither."""
    for key in stage.hydra_args:
        assert key[0] not in "+~", (
            f"{where}: {key} is an add/delete override; the key is declared in the config"
        )
    return [
        (key, value)
        for key, value in stage.hydra_args.items()
        if key != PHYSICS_SELECTOR and key.startswith("env.") == env
    ]


def _assert_moves_declared_value(pristine: object, effective: object, key: str, where: str) -> None:
    """A recipe override moves a declared value: a different value of the config's
    own Python type (bool is not int; a yaml ``null`` accepts any scalar). A tuple — an
    ADR range ``(initial, max)`` — is one value, restated whole: dex-rl parses the
    rendered pair as a list of the same length and element types. A yaml value spelled
    exactly ``???`` is a required override (a PBT block's ``num_policies``), as is a cfg
    ``MISSING`` (the Newton triangle-pair capacity): it declares no type here, and the
    recipe still states a value."""
    if isinstance(pristine, tuple):
        assert isinstance(effective, list) and len(effective) == len(pristine), (
            f"{where}: {key}={effective!r} is not a {len(pristine)}-element range like {pristine!r}"
        )
        for declared, moved in zip(pristine, effective):
            assert type(moved) is type(declared), (
                f"{where}: {key}={effective!r} has element type {type(moved).__name__}; the "
                f"config declares {type(declared).__name__} ({pristine!r})"
            )
        assert tuple(effective) != pristine, (
            f"{where}: {key}={effective!r} restates the config's value"
        )
        return
    assert not isinstance(pristine, (dict, list)), f"{where}: {key} overrides a whole block"
    assert not isinstance(effective, (dict, list)), f"{where}: {key} overrides a whole block"
    # configclass copies MISSING into fresh sentinels, so the type is the test.
    required = pristine == REQUIRED_MARKER or isinstance(pristine, type(MISSING))
    if pristine is not None and not required:
        assert type(effective) is type(pristine), (
            f"{where}: {key}={effective!r} has type {type(effective).__name__}; the config "
            f"declares type {type(pristine).__name__} ({pristine!r})"
        )
    assert effective != pristine, f"{where}: {key}={effective!r} restates the config's value"


def _check_agent_overrides(stage: Stage, where: str) -> None:
    overrides = _overrides(stage, where, env=False)
    pristine_cfg = _pristine_agent_yaml(stage)
    effective_cfg = _effective_agent_cfg(stage)
    for key, _ in overrides:
        try:
            pristine = _walk(pristine_cfg, key)
        except KeyError as missing:
            raise AssertionError(
                f"{where}: {key} introduces a key the agent yaml does not spell (missing at "
                f"{missing.args[0]}); declare it there with its default"
            ) from None
        _assert_moves_declared_value(pristine, _walk(effective_cfg, key), key, where)


def _check_physics_selector(stage: Stage, where: str) -> None:
    """A stated selector moves the physics off the default: it names one of
    ``DextrahPhysicsCfg``'s other presets."""
    presets = DextrahPhysicsCfg()
    others = sorted(
        name
        for name in presets.to_dict()
        if name != "default" and getattr(presets, name) != presets.default
    )
    for selected in _physics(stage):
        assert selected in others, (
            f"{where}: {PHYSICS_SELECTOR}={selected} names no non-default physics preset; choose one of {others}"
        )


def _check_env_overrides(stage: Stage, where: str) -> None:
    _check_physics_selector(stage, where)
    overrides = _overrides(stage, where, env=True)
    cfg = _task_cfg(stage.cli_args["task"], _physics(stage))
    problems = env_override_key_problems(cfg, render_hydra_args(stage.hydra_args))
    assert problems == [], f"{where}: env override keys the task cfg does not declare: {problems}"
    effective_cfg = _effective_agent_cfg(stage)
    for key, _ in overrides:
        pristine, effective = _attr_walk(cfg, key), _walk(effective_cfg, key)
        if (
            key == ADR_START_OVERRIDE
            and stage.cli_args["algorithm"] == "dagger"
            and effective == pristine
        ):
            # Stated at the cfg's value it still acts: a DAgger stage that states its ADR
            # start is held there, not at its teacher's level (teacher_adr.pin_student_adr).
            continue
        if key in CONTACT_KEYS and effective == pristine:
            # A Newton twin states its contact block whole, at the preset's values too: the
            # starting point the Newton parity experiment tunes, never left to the preset.
            assert type(effective) is type(pristine), (
                f"{where}: {key}={effective!r} has type {type(effective).__name__}; the config "
                f"declares type {type(pristine).__name__} ({pristine!r})"
            )
            continue
        _assert_moves_declared_value(pristine, effective, key, where)


@pytest.mark.parametrize("path", RECIPES, ids=_recipe_id)
def test_recipe_is_a_dex_rl_program_run_that_states_its_inputs(path: Path) -> None:
    for stage, where in _stages(path):
        cfg = _task_cfg(stage.cli_args["task"], _physics(stage))
        assert isinstance(cfg, ProgramEnvCfg), (
            f"{where}: {stage.cli_args['task']} is not a program task"
        )
        assert stage.cli_args["wandb_project"] == "???", (
            f"{where}: every launch states its W&B project"
        )
        # A program run states its env values in the recipe's hydra_args, never in an agent
        # yaml's env: block, its own or an included one's: program training refuses the block.
        authored = authored_env_keys(
            load_dex_rl_cfg(
                config_path=str(REPO_ROOT / stage.cli_args["config_path"]),
                algorithm=stage.cli_args["algorithm"],
                extra_args=[],
            )
        )
        assert authored == [], (
            f"{where}: the agent yaml's env: block sets {authored}; state them in hydra_args"
        )
        if stage.cli_args["algorithm"] == "dagger":
            # A regularly-retrained artefact: every run states its teacher.
            assert stage.cli_args["teacher_ckpt"] == "???", (
                f"{where}: teacher_ckpt is a per-run input"
            )


@pytest.mark.parametrize("path", RECIPES, ids=_recipe_id)
def test_recipe_pins_exactly_the_trees_its_run_declares(path: Path) -> None:
    # Training refuses the mismatch at bind_run_trees, after the job has been scheduled.
    for stage, where in _stages(path):
        dextrah.envs.register_task(stage.cli_args["task"])
        declared = run_trees(stage.cli_args["task"], _pristine_agent_yaml(stage))
        recipe_pinned = declared.keys() - fabrics_tree_pins(declared).keys()
        assert set(stage.assets) == recipe_pinned, (
            f"{where}: assets: names {sorted(stage.assets)}, the run declares "
            f"{sorted(recipe_pinned)} that fabrics-sim does not pin"
        )


@pytest.mark.parametrize("path", RECIPES, ids=_recipe_id)
def test_agent_overrides_move_values_the_agent_yaml_declares(path: Path) -> None:
    for stage, where in _stages(path):
        _check_agent_overrides(stage, where)


@pytest.mark.parametrize("path", RECIPES, ids=_recipe_id)
def test_env_overrides_move_values_the_task_cfg_declares(path: Path) -> None:
    for stage, where in _stages(path):
        _check_env_overrides(stage, where)


@pytest.mark.parametrize("path", RECIPES, ids=_recipe_id)
def test_a_dagger_stage_trains_with_its_curriculum_frozen(path: Path, tmp_path: Path) -> None:
    """Each DAgger stage, as its recipe states it and under a launch's trailing ADR start, is
    held where scripts/rl/train.py pins it, advancement off: at the start the run states,
    else at its teacher checkpoint's level; a task stating ``start_at_max_adr`` lifts either
    to max."""
    teacher = str(tmp_path / "nn" / "teacher.pth")
    for stage, where in _stages(path):
        if stage.cli_args["algorithm"] != "dagger":
            continue
        num = _task_cfg(stage.cli_args["task"], _physics(stage)).num_adr_increments
        teacher_level, trailing_start = num // 4, num // 2
        Path(teacher).parent.mkdir(exist_ok=True)
        CheckpointMetadata(adr_level=teacher_level).save(sidecar_path(teacher))
        stated = {key: value for key, value in stage.hydra_args.items() if key.startswith("env.")}
        for env_args in (stated, {**stated, ADR_START_OVERRIDE: trailing_start}):
            # Uncached: the pin writes the cfg.
            cfg = _task_cfg.__wrapped__(stage.cli_args["task"], _physics(stage))
            tokens = render_hydra_args(env_args)
            apply_overrides(cfg, tokens, "env")
            pin_student_adr(cfg, teacher, tokens)
            validate_program_cfg(cfg)
            start = env_args.get(ADR_START_OVERRIDE, teacher_level)
            expected = num if type(cfg)().start_at_max_adr else start
            assert (cfg.starting_adr_increments, cfg.enable_adr_advancement) == (expected, False), (
                f"{where} with {tokens}: [start, advancement] "
                f"[{cfg.starting_adr_increments}, {cfg.enable_adr_advancement}], expected "
                f"[{expected}, False] (teacher level {teacher_level})"
            )


def _ignore_keys(agent: dict) -> list[str]:
    """The normalizer's ignore keys as dex-rl reads them: absent is none
    (``dex_rl/utils/normalization.py``, ``obs.get("ignore_keys", [])``), and a reference to
    another key of the yaml is that key's value (dex-rl resolves ``algo_cfg`` whole)."""
    keys = OmegaConf.select(
        OmegaConf.create(agent), "algo_cfg.normalization.obs.ignore_keys", default=[]
    )
    return list(keys)


@pytest.mark.parametrize("path", RECIPES, ids=_recipe_id)
def test_agent_yaml_groups_name_the_channels_the_policy_reads(path: Path) -> None:
    for stage, where in _stages(path):
        cfg = _effective_agent_cfg(stage)
        obs = cfg["obs_groups"]["obs"]
        states = cfg["obs_groups"].get("states", [])
        assert obs == list(cfg["policy"]["obs_specs"]), (
            f"{where}: obs_groups.obs != policy.obs_specs"
        )
        ignore_keys = _ignore_keys(cfg)
        assert set(ignore_keys) <= set(obs) | set(states), (
            f"{where}: normalizer ignore_keys name channels no group reads: "
            f"{sorted(set(ignore_keys) - set(obs) - set(states))}"
        )
        if stage.cli_args["algorithm"] == "dagger":
            assert "teacher" in cfg["obs_groups"], (
                f"{where}: a DAgger student declares obs_groups.teacher"
            )
            image_keys = {
                key for key in cfg["policy"]["obs_specs"] if key.startswith(("img_", "depth_"))
            }
            vision_keys = cfg["algo_cfg"].get("vision_obs_keys", [])
            assert set(vision_keys) == image_keys, (
                f"{where}: vision_obs_keys {vision_keys} != the policy image channels {sorted(image_keys)}"
            )


@pytest.mark.parametrize("stem", LIFT_VISION_STUDENTS)
def test_lift_vision_student_spawns_shared_prototypes(stem: str) -> None:
    program = _recipe(recipe_path(f"{stem}.yaml"))
    assert "env.objects.spawn_per_env" not in program.hydra_args
    assert _task_cfg(program.cli_args["task"]).objects.spawn_per_env is False


# With the evaluation viewport video on, the full-observation RS FMB chain (4 GPUs x 4096 envs,
# the same scene) was killed for memory at simulation start at a 480Gi half-node request, the
# visuotactile student's rank 0 lost its GPU in the renderer at an evaluation, and at 4096 envs
# the Kuka-Allegro insertion runs' video exhausts rank 0's GPU memory at the first evaluation.
INSERTION_VIDEO_OFF = sorted(
    [
        *RECIPE_DIR.rglob("rizon_sharpa_insertion_posttrain_fmb*.yaml"),
        recipe_path("rizon_sharpa_insertion_distill_posttrain_fmb_visuotactile.yaml"),
        *RECIPE_DIR.rglob("kuka_allegro_insertion_posttrain_fmb*.yaml"),
    ]
)


@pytest.mark.parametrize("path", INSERTION_VIDEO_OFF, ids=_recipe_id)
def test_insertion_stages_train_with_the_evaluation_video_off(path: Path) -> None:
    for stage, where in _stages(path):
        assert stage.hydra_args.get("evaluation.video.enabled") is False, where


# The Kuka-Allegro lift reward-shaping terms the curiosity bonus stands in for: every unshaped
# RND recipe zeroes all three, so the three runs stay comparable.
KA_LIFT_UNSHAPED = {
    "env.static_params_dict.reward_weights.hand_to_object_weight": 0.0,
    "env.adr_custom_cfg_dict.reward_weights.lift_weight": [0.0, 0.0],
    "env.adr_custom_cfg_dict.reward_weights.finger_curl_reg": [0.0, 0.0],
}


@pytest.mark.parametrize("algorithm", ("ppo", "sac", "td3"))
def test_ka_rnd_recipe_zeroes_every_shaping_term(algorithm: str) -> None:
    recipe = load_recipe(recipe_path(f"kuka_allegro_lift_{algorithm}_rnd_unshaped.yaml"))
    assert recipe.single_stage.hydra_args == KA_LIFT_UNSHAPED


def test_every_recipe_stage_is_pinned() -> None:
    stages = {where for path in RECIPES for _, where in _stages(path)}
    assert stages == set(PINS), (
        f"unpinned stages {sorted(stages - set(PINS))}; pins with no recipe stage {sorted(set(PINS) - stages)}"
    )


@pytest.mark.parametrize("label", sorted(PINS))
def test_agent_yaml_mirrors_its_layout(label: str) -> None:
    task, layout, teacher = PINS[label]
    stem, _, stage_name = label.partition(":")
    path = recipe_path(f"{stem}.yaml")
    assert path.is_file(), f"{stem}: recipe missing from {RECIPE_DIR.relative_to(REPO_ROOT)}"
    stage = next(stage for stage in _recipe(path).stages if stage.name == (stage_name or None))
    assert stage.cli_args["task"] == task
    cfg = _pristine_agent_yaml(stage)
    groups = cfg["obs_groups"]
    critic = layout.roles["critic"].names if "critic" in layout.roles else ()
    assert groups["obs"] == list(layout.roles["policy"].names), (
        f"{label}: obs_groups.obs != the policy layout"
    )
    assert groups["states"] == list(critic), f"{label}: obs_groups.states != the critic layout"
    assert list(cfg["policy"]["obs_specs"]) == groups["obs"], (
        f"{label}: policy.obs_specs != obs_groups.obs"
    )
    if teacher is None:
        assert "teacher" not in layout.roles and "teacher" not in groups, (
            f"{label}: a PPO teacher declares no teacher group"
        )
    else:
        assert groups["teacher"] == list(teacher.names), (
            f"{label}: obs_groups.teacher != its teacher's policy channels"
        )


# The clutter lifts' recipes with touch, each beside the camera recipe it adds touch to.
TACTILE_TWINS = {
    "rizon_sharpa_clutter_lift_tactile_foveated_ppo": "rizon_sharpa_clutter_lift_foveated_ppo",
    "rizon_sharpa_clutter_lift_tactile_fixed_camera_ppo": (
        "rizon_sharpa_clutter_lift_fixed_camera_ppo"
    ),
}
TACTILE_CHANNELS = ["sharpa_tactile_deform", "sharpa_tactile_anchor_xyz"]


@pytest.mark.parametrize("stem", sorted(TACTILE_TWINS))
def test_tactile_clutter_recipe_is_its_camera_recipe_with_touch(stem: str) -> None:
    """The run differs in the task, the tactile maps' tree and the agent yaml alone, and the
    agent yaml in the tactile channels, their encoder and the columns it adds to the recurrent
    encoder."""
    tactile, camera = (
        _recipe(recipe_path(f"{name}.yaml")).single_stage for name in (stem, TACTILE_TWINS[stem])
    )
    assert _diff(tactile.assets, camera.assets) == {RIZON_SHARPA_TACTILE_TREE}
    assert tactile.hydra_args == camera.hydra_args
    assert _diff(tactile.cli_args, camera.cli_args) == {"task", "config_path", "experiment_name"}

    agent, base = _pristine_agent_yaml(tactile), _pristine_agent_yaml(camera)
    assert _diff(agent, base) == {"obs_normalization_ignore_keys", "policy", "obs_groups"}
    ignore_keys = "obs_normalization_ignore_keys"
    assert agent[ignore_keys] == base[ignore_keys] + TACTILE_CHANNELS
    assert agent["algo_cfg"]["normalization"]["obs"]["ignore_keys"] == f"${{{ignore_keys}}}"
    assert agent["obs_groups"] == {
        **base["obs_groups"],
        "obs": base["obs_groups"]["obs"] + TACTILE_CHANNELS,
    }
    policy, base_policy = agent["policy"], base["policy"]
    assert _diff(policy, base_policy) == {"obs_specs", "graph"}
    assert list(policy["obs_specs"]) == list(base_policy["obs_specs"]) + TACTILE_CHANNELS
    graph, base_graph = policy["graph"], base_policy["graph"]
    assert _diff(graph, base_graph) == {"tactile_encoder", "concat_obs", "encoder"}
    assert "tactile_encoder" not in base_graph
    encoder = graph["tactile_encoder"]
    assert encoder["inputs"] == dict(zip(("tactile", "anchor"), TACTILE_CHANNELS))
    assert _diff(graph["concat_obs"], base_graph["concat_obs"]) == {"inputs"}
    assert graph["concat_obs"]["inputs"] == [
        *base_graph["concat_obs"]["inputs"],
        encoder["outputs"]["embedding"],
    ]
    assert _diff(graph["encoder"], base_graph["encoder"]) == {"input_dim"}
    base_dim = base_graph["encoder"]["input_dim"]
    assert graph["encoder"]["input_dim"] == base_dim.replace("'}", f" + {encoder['embed_dim']}'}}")


# ── the Newton twins: the PhysX twin's job on Newton MJWarp ──


def _newton_twin_problems(newton: Recipe, physx: Recipe) -> list[str]:
    """How ``newton`` departs from ``physx`` beyond the selector, the ``_newton`` experiment
    names, the contact block, which it states whole, and the triangle-pair capacity."""
    problems = []
    # load_recipe lifts mounts out of the stages and the submission stages them as cluster inputs
    if newton.mounts != physx.mounts:
        problems.append(f"recipe: mounts {newton.mounts} != the PhysX twin's {physx.mounts}")
    if [stage.name for stage in newton.stages] != [stage.name for stage in physx.stages]:
        return [f"stages {[stage.name for stage in newton.stages]} != the PhysX twin's"]
    for twin, base in zip(newton.stages, physx.stages):
        where = base.name or "recipe"
        name = base.cli_args["experiment_name"]
        expected_cli = {**base.cli_args, "experiment_name": f"{name}{NEWTON_SUFFIX}"}
        if twin.cli_args != expected_cli:
            problems.append(
                f"{where}: cli args differ: {sorted(_diff(twin.cli_args, expected_cli))}"
            )
        if PHYSICS_SELECTOR in base.hydra_args or set(NEWTON_KEYS) & base.hydra_args.keys():
            problems.append(f"{where}: the PhysX twin states a Newton key")
        missing = [key for key in CONTACT_KEYS if key not in twin.hydra_args]
        if missing:
            problems.append(f"{where}: the contact block does not state {missing}")
        if CAPACITY_KEY not in twin.hydra_args:
            problems.append(f"{where}: the twin does not state {CAPACITY_KEY}")
        expected_hydra = {PHYSICS_SELECTOR: NEWTON, **base.hydra_args}
        rest = {key: value for key, value in twin.hydra_args.items() if key not in NEWTON_KEYS}
        if rest != expected_hydra:
            problems.append(f"{where}: hydra args differ: {sorted(_diff(rest, expected_hydra))}")
        if twin.handoff != base.handoff:
            problems.append(f"{where}: handoff {twin.handoff} != {base.handoff}")
        if twin.assets != base.assets:
            problems.append(f"{where}: assets differ: {sorted(_diff(twin.assets, base.assets))}")
    return problems


def _diff(actual: dict[str, object], expected: dict[str, object]) -> set[str]:
    return {
        key
        for key in actual.keys() | expected.keys()
        if key not in actual or key not in expected or actual[key] != expected[key]
    }


def _starting_contact(stem: str) -> dict[str, object]:
    """Resolve contact from the KA cspace lift/FMB or RS reposing 5 ms bundle or preset."""
    if stem in TEACHER_CONTACT:
        return _starting_contact(TEACHER_CONTACT[stem])
    if stem in (
        "kuka_allegro_lift_teacher_cspace",
        "kuka_allegro_insertion_posttrain_fmb",
        *RS_REPOSING_TWINS,
    ):
        time_constant_s = 0.005
        return dict(
            zip(CONTACT_KEYS, (1 / time_constant_s**2, 2 / time_constant_s, 1), strict=True)
        )
    return {
        key: _attr_walk(DextrahMJWarpCfg(), key.removeprefix("env.sim.")) for key in CONTACT_KEYS
    }


def test_every_newton_recipe_is_a_declared_twin() -> None:
    newton = {path.stem for path in RECIPES if path.stem.endswith(NEWTON_SUFFIX)}
    assert newton == {f"{stem}{NEWTON_SUFFIX}" for stem in NEWTON_TWINS}
    selecting = {
        path.stem for path in RECIPES if any(_physics(stage) for stage, _ in _stages(path))
    }
    assert selecting == newton, f"only a Newton twin selects physics: {sorted(selecting ^ newton)}"


@pytest.mark.parametrize("stem", NEWTON_TWINS)
def test_newton_twin_is_its_physx_twin_on_newton(stem: str) -> None:
    newton = _recipe(recipe_path(f"{stem}{NEWTON_SUFFIX}.yaml"))
    assert _newton_twin_problems(newton, _recipe(recipe_path(f"{stem}.yaml"))) == []


@pytest.mark.parametrize("stem", NEWTON_TWINS)
def test_newton_twin_starts_from_its_contact_block(stem: str) -> None:
    for stage, where in _stages(recipe_path(f"{stem}{NEWTON_SUFFIX}.yaml")):
        stated = {key: stage.hydra_args[key] for key in CONTACT_KEYS}
        assert stated == _starting_contact(stem), where


@pytest.mark.parametrize("stem", NEWTON_TWINS)
def test_newton_twin_resolves_to_the_qualified_mjwarp_leaf(stem: str) -> None:
    """Each stage's cfg, overrides applied as the dex-rl host applies them, validates on
    MJWarp and carries the stated contact block and triangle-pair capacity."""
    for stage, where in _stages(recipe_path(f"{stem}{NEWTON_SUFFIX}.yaml")):
        cfg = resolve_presets(
            gym.spec(stage.cli_args["task"]).kwargs["env_cfg_entry_point"](), selected=(NEWTON,)
        )
        env_args = {key: value for key, value in stage.hydra_args.items() if key.startswith("env.")}
        apply_overrides(cfg, render_hydra_args(env_args), "env")
        validate_program_cfg(cfg)
        assert isinstance(cfg.sim.physics, DextrahMJWarpCfg), where
        for key in NEWTON_KEYS:
            assert _attr_walk(cfg, key) == stage.hydra_args[key], f"{where}: {key}"


EXTRA_MOUNT = "swift://host/AUTH_team/job-data/:dex/job-data"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"drop": ("pbt.num_policies",)}, "hydra args differ: ['pbt.num_policies']"),
        (
            {"hydra_args": {"env.episode_length_s": 8.0}},
            "hydra args differ: ['env.episode_length_s']",
        ),
        ({"drop": (CONTACT_KEYS[2],)}, f"the contact block does not state ['{CONTACT_KEYS[2]}']"),
        ({"drop": (CAPACITY_KEY,)}, f"the twin does not state {CAPACITY_KEY}"),
        ({"drop": (PHYSICS_SELECTOR,)}, f"hydra args differ: ['{PHYSICS_SELECTOR}']"),
        ({"cli_args": {"num_envs": 1024}}, "cli args differ: ['num_envs']"),
        (
            {"cli_args": {"experiment_name": "kuka_allegro_reposing_pretrain_pbt"}},
            "cli args differ: ['experiment_name']",
        ),
        ({"mounts": [EXTRA_MOUNT]}, f"mounts {[EXTRA_MOUNT]} != the PhysX twin's []"),
        (
            {
                "assets": {
                    "robot": "hf://datasets/test/assets@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/robots/x/v2"
                }
            },
            "assets differ: ['robot']",
        ),
    ],
    ids=[
        "dropped-override",
        "moved-task-value",
        "dropped-contact-key",
        "dropped-capacity",
        "dropped-selector",
        "num-envs",
        "experiment-name",
        "added-mount",
        "pinned-tree",
    ],
)
def test_newton_twin_check_refuses_a_departure(change: dict[str, object], message: str) -> None:
    stem = "kuka_allegro_reposing_pretrain_pbt"
    stage = _recipe(recipe_path(f"{stem}{NEWTON_SUFFIX}.yaml")).single_stage
    hydra_args = {
        key: value for key, value in stage.hydra_args.items() if key not in change.get("drop", ())
    }
    misstated = Stage(
        name=None,
        cli_args={**stage.cli_args, **change.get("cli_args", {})},
        hydra_args={**hydra_args, **change.get("hydra_args", {})},
        assets={**stage.assets, **change.get("assets", {})},
    )
    problems = _newton_twin_problems(
        Recipe(path=RECIPE_DIR, stages=[misstated], mounts=change.get("mounts", [])),
        _recipe(recipe_path(f"{stem}.yaml")),
    )
    assert problems == [f"recipe: {message}"]


# ── the walk can fail: a recipe that misstates its configs, on the KA teacher's yaml ──


def _misstated_stage(**hydra_args: object) -> Stage:
    base = _recipe(recipe_path(f"{KA_TEACHER_STEM}.yaml")).single_stage
    return Stage(name=None, cli_args=base.cli_args, hydra_args=hydra_args, assets=base.assets)


@pytest.mark.parametrize(
    ("hydra_args", "message"),
    [
        ({"algo_cfg.seq_length": 24}, "restates the config's value"),
        ({"algo_cfg.optimizer.lr": 1}, "has type int; the config declares type float"),
        ({"algo_cfg.clip_value": 1}, "has type int; the config declares type bool"),
        # dex-rl itself creates this key under algo_cfg; the recipe rule refuses it first.
        ({"algo_cfg.optimizr.lr": "1e-5"}, "introduces a key the agent yaml does not spell"),
        ({"algo_cfg.optimizer": 1}, "overrides a whole block"),
        ({"+algo_cfg.seq_length": 12}, "is an add/delete override"),
        ({"env.truncate_episodes_on_success": False}, "restates the config's value"),
        # only a DAgger stage's stated start acts at the cfg's value (it skips the teacher pin)
        ({ADR_START_OVERRIDE: 0}, "restates the config's value"),
        ({"env.episode_length_s": 20}, "has type int; the config declares type float"),
        (
            {"env.truncate_episodes_on_succes": True},
            "env override keys the task cfg does not declare",
        ),
        ({PHYSICS_SELECTOR: "physx"}, "names no non-default physics preset"),
        ({PHYSICS_SELECTOR: "newton"}, "names no non-default physics preset"),
        # a Newton contact key walks the leaf the selector resolves, never PhysX's
        ({CONTACT_KEYS[0]: 40000.0}, "env override keys the task cfg does not declare"),
        ({CAPACITY_KEY: 1_000_000}, "env override keys the task cfg does not declare"),
        # stated at the preset's value it is still a float
        (
            {PHYSICS_SELECTOR: NEWTON, CONTACT_KEYS[0]: 2500},
            "has type int; the config declares type float",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else "+".join(value),
)
def test_walk_refuses_a_recipe_that_misstates_its_configs(
    hydra_args: dict[str, object], message: str
) -> None:
    stage = _misstated_stage(**hydra_args)
    key = next(iter(hydra_args)).lstrip("+~")
    check = (
        _check_env_overrides
        if key.startswith("env.") or key == PHYSICS_SELECTOR
        else _check_agent_overrides
    )
    with pytest.raises(AssertionError, match=message):
        check(stage, "misstated")


# ── a yaml ``???`` is a required override: the recipe states it, of any type ──


def test_a_required_yaml_value_takes_the_recipes_type() -> None:
    _assert_moves_declared_value(REQUIRED_MARKER, 8, "pbt.num_policies", "required")


def test_a_required_cfg_value_takes_the_recipes_type() -> None:
    unset = DextrahMJWarpCfg().collision_cfg.max_triangle_pairs
    _assert_moves_declared_value(unset, 2_000_000, CAPACITY_KEY, "required")


@pytest.mark.parametrize(
    ("pristine", "effective", "message"),
    [
        (REQUIRED_MARKER, REQUIRED_MARKER, "restates the config's value"),
        ("??", 8, "has type int; the config declares type str"),
        ("filesystem", 8, "has type int; the config declares type str"),
    ],
    ids=["restated", "near-miss", "declared-string"],
)
def test_only_the_literal_marker_is_exempt_from_the_type_check(
    pristine: str, effective: object, message: str
) -> None:
    with pytest.raises(AssertionError, match=message):
        _assert_moves_declared_value(pristine, effective, "pbt.num_policies", "required")
