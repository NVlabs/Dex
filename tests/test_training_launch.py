"""Tests for the training recipe launcher (dextrah.training.launch)."""

import argparse
import base64
import contextlib
import io
import shlex
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import ANY, Mock, patch

import dex_rl  # noqa: F401 — registers the dexrl: include scheme
import torch
import yaml
from neural_blocks.utils.yaml_load import load_yaml

from dextrah.training import launch
from dextrah.training.launch import (
    RECIPE_DIR,
    REPO_ROOT,
    Recipe,
    RecipeError,
    Stage,
    build_command,
    consume_pbt_restart,
    job_dirs,
    latest_checkpoint,
    load_recipe,
    main,
    pbt_restart_command,
    prepare_job_dirs,
    render_cli_args,
    render_hydra_args,
    render_value,
    run_training,
)
from dextrah.training.pbt.restart_supervisor import PbtSupervisor, validated_restart_pin
from tests.recipe_paths import recipe_path


def _dotted_keys(mapping: dict[str, object], prefix: str = "") -> list[str]:
    """Every leaf of a nested mapping as a dotted key, in document order."""
    keys = []
    for key, value in mapping.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            keys.extend(_dotted_keys(value, f"{dotted}."))
        else:
            keys.append(dotted)
    return keys


def make_recipe(**kwargs) -> Recipe:
    fields = {
        "path": Path("/tmp/recipe.yaml"),
        "cli_args": {
            "algorithm": "ppo",
            "headless": True,
            "task": "Dextrah-KukaAllegro-Pose-Lift-Program",
        },
        "hydra_args": {"algo_cfg.minibatch_size": 24576},
        "mounts": [],
    }
    fields.update(kwargs)
    # A flat recipe is one unnamed stage; keep the cli_args/hydra_args kwargs
    # so the many callers read as before.
    stage = Stage(
        name=None,
        cli_args=fields.pop("cli_args"),
        hydra_args=fields.pop("hydra_args"),
        assets=fields.pop("assets", {}),
    )
    return Recipe(stages=[stage], **fields)


def write_recipe(tmpdir: str, text: str) -> str:
    path = Path(tmpdir) / "recipe.yaml"
    path.write_text(text)
    return str(path)


def write_complete_checkpoint(path: Path) -> None:
    """Write the minimum structure shared by current torch.save archives."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("checkpoint/data.pkl", b"")
        archive.writestr("checkpoint/version", b"3\n")


def mark_training_complete(env: dict[str, str]) -> None:
    """Model a training entrypoint reaching its clean end in launcher tests."""
    Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()


def training_outcomes(returncodes: list[int]):
    """Return a subprocess fake that emits sentinels for successful children."""
    outcomes = iter(returncodes)

    def run(cmd, cwd=None, env=None):
        del cmd, cwd
        returncode = next(outcomes)
        if returncode == 0 and launch.COMPLETED_FILE_ENV in env:
            mark_training_complete(env)
        return Mock(returncode=returncode)

    return run


VALID_RECIPE = """
algorithm: ppo
hydra_args:
  algo_cfg.minibatch_size: 24576
"""


class TestRenderValue(unittest.TestCase):
    def test_bool_renders_lowercase(self):
        self.assertEqual(render_value(True), "true")
        self.assertEqual(render_value(False), "false")

    def test_list_renders_compact(self):
        self.assertEqual(render_value([1.0, 0.0]), "[1.0,0.0]")
        self.assertEqual(render_value([]), "[]")
        self.assertEqual(render_value(["a", "b"]), "[a,b]")

    def test_numbers_and_strings(self):
        self.assertEqual(render_value(4096), "4096")
        self.assertEqual(render_value(0.998), "0.998")
        self.assertEqual(render_value("wandb:<entity>/proj/run"), "wandb:<entity>/proj/run")
        self.assertEqual(render_value(""), "")

    def test_none_raises(self):
        with self.assertRaises(RecipeError):
            render_value(None)


class TestRenderCliArgs(unittest.TestCase):
    def test_values_and_order(self):
        args = render_cli_args({"algorithm": "ppo", "seed": -1, "num_envs": 4096})
        self.assertEqual(args, ["--algorithm=ppo", "--seed=-1", "--num_envs=4096"])

    def test_true_is_bare_flag(self):
        self.assertEqual(render_cli_args({"enable_cameras": True}), ["--enable_cameras"])

    def test_false_and_none_are_omitted(self):
        self.assertEqual(render_cli_args({"video": False, "teacher_ckpt": None}), [])

    def test_empty_string_renders_empty_rhs(self):
        self.assertEqual(render_cli_args({"teacher_ckpt": ""}), ["--teacher_ckpt="])


class TestRenderHydraArgs(unittest.TestCase):
    def test_values_and_order(self):
        overrides = {
            "algo_cfg.minibatch_size": 24576,
            "algo_cfg.gamma": 0.998,
            "algo_cfg.amp_dtype": "bf16",
            "env.objects_dir": "visdex_objects",
        }
        self.assertEqual(
            render_hydra_args(overrides),
            [
                "algo_cfg.minibatch_size=24576",
                "algo_cfg.gamma=0.998",
                "algo_cfg.amp_dtype=bf16",
                "env.objects_dir=visdex_objects",
            ],
        )

    def test_keys_pass_through_verbatim(self):
        overrides = {
            "++pbt.enabled": True,
            "+pbt.backend": "filesystem",
            r"++pbt.mutation.algo_cfg\.optimizer\.lr": "mutate_float",
        }
        self.assertEqual(
            render_hydra_args(overrides),
            [
                "++pbt.enabled=true",
                "+pbt.backend=filesystem",
                r"++pbt.mutation.algo_cfg\.optimizer\.lr=mutate_float",
            ],
        )

    def test_empty_string_value(self):
        self.assertEqual(render_hydra_args({"env.objects_dir": ""}), ["env.objects_dir="])

    def test_none_raises(self):
        with self.assertRaises(RecipeError):
            render_hydra_args({"env.objects_dir": None})


class TestLoadRecipe(unittest.TestCase):
    def test_valid_recipe_loads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recipe = load_recipe(write_recipe(tmpdir, VALID_RECIPE))
            self.assertEqual(recipe.cli_args, {"algorithm": "ppo"})

    def test_unknown_recipe_name_lists_available(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            recipes = root / "configs" / "train"
            method = recipes / "method"
            method.mkdir(parents=True)
            (method / "teacher.yaml").write_text(VALID_RECIPE)
            with (
                patch.object(launch, "REPO_ROOT", root),
                patch.object(launch, "RECIPE_DIR", recipes),
            ):
                with self.assertRaisesRegex(RecipeError, "configs/train/method/teacher.yaml"):
                    load_recipe("no_such_recipe")

    def test_missing_hydra_args_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = write_recipe(tmpdir, "algorithm: ppo\n")
            with self.assertRaisesRegex(RecipeError, "missing key"):
                load_recipe(path)

    def test_framework_key_is_an_unknown_training_flag(self):
        # The launcher consumes no framework key: like any undeclared key it
        # renders as a training flag, which the training CLI refuses.
        from dex_rl.utils.launch import add_camera_arg, build_train_parser, validate_train_args
        from isaaclab.app import add_launcher_args

        with tempfile.TemporaryDirectory() as tmpdir:
            recipe = load_recipe(write_recipe(tmpdir, "framework: dex_rl\n" + VALID_RECIPE))
        flags = render_cli_args(
            {"task": "Dextrah-KukaAllegro-Pose-Lift-Program", **recipe.cli_args}
        )
        self.assertIn("--framework=dex_rl", flags)
        parser = build_train_parser()
        add_launcher_args(parser)
        add_camera_arg(parser)
        args, extra_args = parser.parse_known_args(flags)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            validate_train_args(args, extra_args, parser)
        self.assertIn("Unrecognized arguments: --framework=dex_rl", stderr.getvalue())

    def test_dagger_recipes_use_supported_training_flags(self):
        from dex_rl.utils.launch import build_train_parser, validate_train_args

        for name in ("kuka_allegro_lift_distill_stereo.yaml",):
            with self.subTest(recipe=name):
                recipe = load_recipe(recipe_path(name))
                flags = render_cli_args(
                    {
                        **recipe.cli_args,
                        "wandb_project": "recipe-validation",
                        "teacher_ckpt": "/tmp/teacher.pth",
                    }
                )
                parser = build_train_parser()
                args, extra_args = parser.parse_known_args(flags)
                validate_train_args(args, extra_args, parser)
                self.assertEqual(args.algorithm, "dagger")
                self.assertEqual(args.task, recipe.cli_args["task"])

    def test_num_gpu_keys_rejected(self):
        for key in ("num_gpu", "num_gpus"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmpdir:
                path = write_recipe(tmpdir, VALID_RECIPE + f"{key}: 8\n")
                with self.assertRaisesRegex(RecipeError, "launcher-owned"):
                    load_recipe(path)

    def test_mapping_valued_flag_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = write_recipe(tmpdir, VALID_RECIPE + "cli_args:\n  seed: -1\n")
            with self.assertRaisesRegex(RecipeError, "mapping"):
                load_recipe(path)

    def test_launcher_owned_cli_arg_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = write_recipe(
                tmpdir, VALID_RECIPE.replace("algorithm: ppo", "algorithm: ppo\nmulti_gpu: true")
            )
            with self.assertRaisesRegex(RecipeError, "launcher-owned"):
                load_recipe(path)

    def test_nested_overrides_rejected(self):
        text = VALID_RECIPE.replace(
            "algo_cfg.minibatch_size: 24576", "algo_cfg:\n    minibatch_size: 24576"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(RecipeError, "flat"):
                load_recipe(write_recipe(tmpdir, text))

    def test_mounts_are_launcher_keys_not_flags(self):
        mount = "swift://bucket/assets/:dex/src/dextrah/assets/extra"
        with tempfile.TemporaryDirectory() as tmpdir:
            recipe = load_recipe(write_recipe(tmpdir, VALID_RECIPE + f"mounts:\n  - {mount}\n"))
        self.assertEqual(recipe.mounts, [mount])
        self.assertNotIn("mounts", recipe.cli_args)
        self.assertNotIn("mounts", " ".join(build_command(recipe, num_gpus=1, passthrough=[])))

    def test_recipe_without_mounts_has_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(load_recipe(write_recipe(tmpdir, VALID_RECIPE)).mounts, [])

    def test_mounts_must_be_a_list_of_url_path(self):
        # Each rejection names what is actually wrong, so the migration hint
        # ("a URL alone has no destination") only appears where it is true.
        cases = {
            "mounts: swift://bucket/a/:/root/dex_ws/a\n": "must be a list",
            "mounts:\n  - swift://bucket/a/\n": "a URL alone has no destination",
            "mounts:\n  - swift://host:9000/bucket\n": "a URL alone has no destination",
            "mounts:\n  - 'swift://bucket/a/:'\n": "the destination must be a path",
            "mounts:\n  - swift://bucket/a/://double\n": "the destination must be a path",
            "mounts:\n  - bucket/a/:/root/dex_ws/a\n": "the URL needs a scheme://",
            "mounts:\n  - 3\n": "URL:PATH strings",
        }
        for text, message in cases.items():
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmpdir:
                with self.assertRaisesRegex(RecipeError, message):
                    load_recipe(write_recipe(tmpdir, VALID_RECIPE + text))

    def test_mount_url_may_carry_a_port(self):
        mount = "swift://host:9000/bucket/:dex/src/dextrah/assets/extra"
        with tempfile.TemporaryDirectory() as tmpdir:
            recipe = load_recipe(write_recipe(tmpdir, VALID_RECIPE + f"mounts:\n  - {mount}\n"))
        self.assertEqual(recipe.mounts, [mount])

    def test_recipe_rejects_normalized_duplicate_mount_destinations(self):
        mounts = (
            "mounts:\n"
            "  - swift://bucket/first/:dex/runtime_assets/bank\n"
            "  - swift://bucket/second/:/root/dex_ws/dex/runtime_assets/./bank\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(RecipeError, "duplicate mount destination"):
                load_recipe(write_recipe(tmpdir, VALID_RECIPE + mounts))

    def test_recipe_rejects_nested_mount_destinations(self):
        for destinations in (
            ("dex/runtime_assets", "dex/runtime_assets/bank"),
            ("/root/dex_ws/dex/runtime_assets/bank", "/root/dex_ws/dex"),
        ):
            with self.subTest(destinations=destinations), tempfile.TemporaryDirectory() as tmpdir:
                mounts = (
                    "mounts:\n"
                    f"  - swift://bucket/first/:{destinations[0]}\n"
                    f"  - swift://bucket/second/:{destinations[1]}\n"
                )
                with self.assertRaisesRegex(RecipeError, "overlapping mount destinations"):
                    load_recipe(write_recipe(tmpdir, VALID_RECIPE + mounts))


class TestBuildCommand(unittest.TestCase):
    def build(self, **kwargs):
        defaults = {"num_gpus": 4, "passthrough": []}
        defaults.update(kwargs)
        recipe = make_recipe(
            cli_args={"algorithm": "ppo", "headless": True, "wandb": True},
            hydra_args={"algo_cfg.minibatch_size": 24576},
        )
        return build_command(recipe, **defaults)

    def test_multi_gpu_command(self):
        cmd = self.build()
        self.assertEqual(
            cmd[:6],
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                "--nproc_per_node=4",
                "scripts/rl/train.py",
            ],
        )
        self.assertIn("--multi_gpu", cmd)
        self.assertIn("--wandb", cmd)
        self.assertIn("--headless", cmd)

    def test_single_gpu_command(self):
        cmd = self.build(num_gpus=1)
        self.assertEqual(cmd[:2], [sys.executable, "scripts/rl/train.py"])
        self.assertNotIn("--multi_gpu", cmd)

    def test_snapshot_passed_through_when_given(self):
        cmd = build_command(
            make_recipe(),
            num_gpus=1,
            passthrough=[],
            snapshot=Path("/root/dex_ws/workspace-snapshot.yaml"),
        )
        self.assertEqual(cmd[-1], "--snapshot_yaml=/root/dex_ws/workspace-snapshot.yaml")

    def test_no_snapshot_flag_without_snapshot(self):
        cmd = build_command(make_recipe(), num_gpus=1, passthrough=[])
        self.assertFalse(any(t.startswith("--snapshot_yaml") for t in cmd))

    def test_resume_resolves_an_algorithm_the_task_module_registers(self):
        """A resumed command looks the algorithm up; one an external task module registers
        is known only once that module is imported."""
        module = (
            "from dex_rl.algos.ppo.algo import PPO\n"
            "from dex_rl.algos.ppo.assembly import assemble_ppo_algorithm\n"
            "from dex_rl.algos.registry import register_algorithm\n"
            "\n"
            "\n"
            "class ExternalPPO(PPO):\n"
            "    pass\n"
            "\n"
            "\n"
            "register_algorithm(\n"
            '    "launch_test_external_ppo",\n'
            "    cls=ExternalPPO,\n"
            "    assemble_algorithm=assemble_ppo_algorithm,\n"
            '    config_family="ppo",\n'
            ")\n"
        )
        recipe = make_recipe(
            cli_args={
                "algorithm": "launch_test_external_ppo",
                "headless": True,
                "task": "External-Task",
                "task_module": "launch_test_external_task_module",
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "launch_test_external_task_module.py").write_text(module)
            sys.path.insert(0, tmpdir)
            try:
                cmd = build_command(recipe, num_gpus=1, passthrough=["--resume=/logs/last.pth"])
            finally:
                sys.path.remove(tmpdir)
                sys.modules.pop("launch_test_external_task_module", None)
        self.assertIn("--resume=/logs/last.pth", cmd)
        self.assertIn("--task_module=launch_test_external_task_module", cmd)

    def test_passthrough_is_last_before_recipe_yaml(self):
        cmd = self.build(passthrough=["algo_cfg.num_updates=2", "--no-wandb"])
        self.assertEqual(
            cmd[-3:],
            [
                "algo_cfg.num_updates=2",
                "--no-wandb",
                "--recipe_yaml=/tmp/recipe.yaml",
            ],
        )


class TestSmoke(unittest.TestCase):
    def test_smoke_shrinks_scale_and_disables_wandb(self):
        self.assertEqual(launch.SMOKE_ENVS, 48)
        recipe = make_recipe(
            cli_args={
                "algorithm": "ppo",
                "config_path": "src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_ppo_cfg.yaml",
            },
            hydra_args={
                "algo_cfg.minibatch_size": 24576,
                "critic.minibatch_size": 24576,
                "env.objects_dir": "visdex_objects",
            },
        )
        cmd = build_command(recipe, num_gpus=1, passthrough=[], smoke=True)
        self.assertIn(f"algo_cfg.num_updates={launch.SMOKE_ITERS}", cmd)
        self.assertIn(f"--num_envs={launch.SMOKE_ENVS}", cmd)
        self.assertIn("--no-wandb", cmd)
        self.assertIn("--wandb_project=smoke", cmd)
        # Every minibatch-like key the recipe declares is shrunk; others aren't.
        self.assertIn(f"algo_cfg.minibatch_size={launch.SMOKE_ENVS}", cmd)
        self.assertIn(f"critic.minibatch_size={launch.SMOKE_ENVS}", cmd)
        self.assertNotIn(f"env.objects_dir={launch.SMOKE_ENVS}", cmd)

    def test_dex_rl_passthrough_still_wins_over_smoke(self):
        recipe = load_recipe("configs/train/lift/kuka_allegro_lift_teacher.yaml")
        cmd = build_command(
            recipe,
            num_gpus=1,
            passthrough=["algo_cfg.num_updates=50"],
            smoke=True,
        )
        self.assertLess(
            cmd.index(f"algo_cfg.num_updates={launch.SMOKE_ITERS}"),
            cmd.index("algo_cfg.num_updates=50"),
        )

    def test_dex_rl_resolved_training_budget(self) -> None:
        from dex_rl.config import TrainingRunConfig
        from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

        for recipe_name, regular_updates in (
            ("rizon_sharpa_lift_teacher.yaml", 30_000),
            ("rizon_sharpa_reposing_pretrain_pbt.yaml", 750_000),
        ):
            recipe = load_recipe(recipe_path(recipe_name))
            for smoke, passthrough, expected_updates in (
                (False, [], regular_updates),
                (True, [], 2),
                (True, ["algo_cfg.num_updates=50"], 50),
            ):
                with self.subTest(recipe=recipe_name, smoke=smoke, passthrough=passthrough):
                    cmd = build_command(recipe, num_gpus=1, passthrough=passthrough, smoke=smoke)
                    cfg = load_dex_rl_cfg(
                        config_path=str(REPO_ROOT / recipe.cli_args["config_path"]),
                        algorithm=recipe.cli_args["algorithm"],
                        extra_args=cmd[2:],
                    )
                    run = TrainingRunConfig.from_dex_rl_cfg(
                        cfg,
                        task_id=recipe.cli_args["task"],
                        algorithm=recipe.cli_args["algorithm"],
                        num_envs=launch.SMOKE_ENVS,
                        device="cpu",
                    )
                    self.assertEqual(run.num_updates, expected_updates)

    def test_no_smoke_overrides_without_the_flag(self):
        cmd = build_command(make_recipe(), num_gpus=1, passthrough=[])
        self.assertNotIn("--no-wandb", cmd)
        self.assertNotIn(f"--num_envs={launch.SMOKE_ENVS}", cmd)

    def test_dex_rl_program_smoke_shrinks_the_agent_yamls_minibatch_keys(self):
        # The teacher recipe names no minibatch key (a recipe only moves an
        # agent-yaml value, never restates one: tests/program/test_recipes.py),
        # so the 4096-env minibatch pinned in the yaml is the launcher's to
        # shrink; the key names come off the yaml.
        recipe = load_recipe("configs/train/lift/kuka_allegro_lift_teacher.yaml")
        self.assertEqual(recipe.hydra_args, {})
        agent_yaml = load_yaml(REPO_ROOT / recipe.cli_args["config_path"])
        expected = {
            key
            for key in _dotted_keys(agent_yaml)
            if key.rsplit(".", 1)[-1] in ("minibatch_size", "batch_size")
        }
        self.assertEqual(expected, {"algo_cfg.minibatch_size", "critic.minibatch_size"})
        cmd = build_command(recipe, num_gpus=1, passthrough=[], smoke=True)
        shrunk = [
            token
            for token in cmd
            if token.endswith(f"={launch.SMOKE_ENVS}") and not token.startswith("--")
        ]
        self.assertEqual(sorted(shrunk), sorted(f"{key}={launch.SMOKE_ENVS}" for key in expected))

    def test_dex_rl_program_smoke_shrinks_a_recipe_moved_minibatch_once(self):
        # The stereo student moves its minibatch to 192 (a real override, not
        # a restatement): the recipe key is shrunk once, the smoke value
        # replacing the recipe's own (build_command drops a recipe token a
        # trailing override shadows), and the yaml's same key adds no
        # duplicate. The student trains no critic, so no critic key appears
        # (dex-rl refuses a token whose section the yaml does not spell).
        recipe = load_recipe("configs/train/lift/kuka_allegro_lift_distill_stereo.yaml")
        full = build_command(recipe, num_gpus=1, passthrough=[])
        cmd = build_command(recipe, num_gpus=1, passthrough=[], smoke=True)
        key = "algo_cfg.minibatch_size"
        self.assertIn(f"{key}=192", full)
        self.assertEqual(
            [token for token in cmd if token.startswith(f"{key}=")],
            [f"{key}={launch.SMOKE_ENVS}"],
        )
        self.assertEqual([token for token in full + cmd if token.startswith("critic.")], [])

    def test_smoke_reads_agent_keys_outside_the_committed_recipe_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            agent_yaml = Path(tmpdir) / "agent.yaml"
            agent_yaml.write_text(
                "algo_cfg:\n  minibatch_size: 24576\ncritic:\n  minibatch_size: 24576\n"
            )
            recipe = make_recipe(
                path=Path(tmpdir) / "direct" / "recipe.yaml",
                cli_args={"algorithm": "ppo", "config_path": str(agent_yaml)},
                hydra_args={"algo_cfg.minibatch_size": 24576},
            )
            cmd = build_command(recipe, num_gpus=1, passthrough=[], smoke=True)
        self.assertIn(f"algo_cfg.minibatch_size={launch.SMOKE_ENVS}", cmd)
        self.assertIn(f"critic.minibatch_size={launch.SMOKE_ENVS}", cmd)

    def test_dex_rl_program_smoke_reads_the_key_names_off_the_agent_yaml(self):
        # The names are the yaml's, not a list in the launcher: a key no
        # committed yaml spells is shrunk, so is one an _include preset
        # supplies (dex-rl's load_yaml resolves presets; yaml.safe_load would
        # miss it), and a key the recipe moves is shrunk once, in its place.
        with tempfile.TemporaryDirectory() as tmpdir:
            recipe_dir = Path(tmpdir) / "configs" / "train"
            agents = Path(tmpdir) / "agents"
            agents.mkdir()
            (agents / "critic_preset.yaml").write_text("minibatch_size: 24576\nnum_epochs: 4\n")
            (agents / "agent.yaml").write_text(
                "algo_cfg:\n  minibatch_size: 24576\n"
                "critic:\n  _include: critic_preset.yaml\n"
                "student:\n  minibatch_size: 24576\n  lr: 1e-4\n"
            )
            recipe = make_recipe(
                path=recipe_dir / "recipe.yaml",
                cli_args={"algorithm": "ppo", "config_path": str(agents / "agent.yaml")},
                hydra_args={"algo_cfg.minibatch_size": 192},
            )
            with patch.object(launch, "RECIPE_DIR", recipe_dir):
                cmd = build_command(recipe, num_gpus=1, passthrough=[], smoke=True)
        shrunk = [
            token
            for token in cmd
            if token.endswith(f"={launch.SMOKE_ENVS}") and not token.startswith("--")
        ]
        self.assertEqual(
            sorted(shrunk),
            sorted(
                f"{key}={launch.SMOKE_ENVS}"
                for key in (
                    "algo_cfg.minibatch_size",
                    "critic.minibatch_size",
                    "student.minibatch_size",
                )
            ),
        )
        self.assertNotIn("algo_cfg.minibatch_size=192", cmd)

    def test_dex_rl_program_smoke_shrinks_a_micro_batch_with_its_minibatch(self):
        # dex-rl refuses a micro-batch that does not divide its minibatch, so the two
        # shrink to the same size.
        with tempfile.TemporaryDirectory() as tmpdir:
            recipe_dir = Path(tmpdir) / "configs" / "train"
            agent_yaml = Path(tmpdir) / "agent.yaml"
            agent_yaml.write_text("algo_cfg:\n  minibatch_size: 312\n  micro_batch_size: 104\n")
            recipe = make_recipe(
                path=recipe_dir / "recipe.yaml",
                cli_args={"algorithm": "ppo", "config_path": str(agent_yaml)},
                hydra_args={},
            )
            with patch.object(launch, "RECIPE_DIR", recipe_dir):
                cmd = build_command(recipe, num_gpus=1, passthrough=[], smoke=True)
        self.assertIn(f"algo_cfg.minibatch_size={launch.SMOKE_ENVS}", cmd)
        self.assertIn(f"algo_cfg.micro_batch_size={launch.SMOKE_ENVS}", cmd)

    def test_dex_rl_program_smoke_leaves_an_omitted_minibatch_to_dex_rl(self):
        # A yaml that spells no minibatch-like key is a supported dex-rl config:
        # dex-rl retains its dataclass default. The command builds with the
        # smoke's env count and no minibatch-like override at all (a key the
        # yaml spells, null included, is still shrunk by name).
        with tempfile.TemporaryDirectory() as tmpdir:
            recipe_dir = Path(tmpdir) / "configs" / "train"
            agent_yaml = Path(tmpdir) / "agent.yaml"
            agent_yaml.write_text("algo_cfg:\n  num_epochs: 4\n")
            recipe = make_recipe(
                path=recipe_dir / "recipe.yaml",
                cli_args={"algorithm": "ppo", "config_path": str(agent_yaml)},
                hydra_args={},
            )
            with patch.object(launch, "RECIPE_DIR", recipe_dir):
                cmd = build_command(recipe, num_gpus=1, passthrough=[], smoke=True)
        self.assertIn(f"--num_envs={launch.SMOKE_ENVS}", cmd)
        minibatch_like = [
            t for t in cmd if t.partition("=")[0].split(".")[-1] in launch._SMOKE_SHRINK_KEYS
        ]
        self.assertEqual(minibatch_like, [])

    def test_dex_rl_program_smoke_requires_the_agent_yaml_under_config_path(self):
        # dex-rl alone falls back to the task's registered dex_rl_entry_point_cfg
        # when --config_path is absent; the launcher consults no registry, so a
        # recipe states its agent yaml and the smoke refuses in words otherwise — a
        # missing key, None or "" alike (the last two render no usable flag).
        for config_path in ("absent", None, ""):
            cli_args: dict[str, object] = {"algorithm": "ppo"}
            if config_path != "absent":
                cli_args["config_path"] = config_path
            with self.subTest(config_path=config_path), tempfile.TemporaryDirectory() as tmpdir:
                recipe_dir = Path(tmpdir) / "configs" / "train"
                recipe = make_recipe(
                    path=recipe_dir / "recipe.yaml",
                    cli_args=cli_args,
                    hydra_args={},
                )
                with patch.object(launch, "RECIPE_DIR", recipe_dir):
                    with self.assertRaises(RecipeError) as caught:
                        build_command(recipe, num_gpus=1, passthrough=[], smoke=True)
                message = str(caught.exception)
                for required in (str(recipe.path), "config_path", "dex_rl_entry_point_cfg"):
                    self.assertIn(required, message)

    def test_dex_rl_program_chain_smoke_zeroes_the_ppo_agent_yamls_warm_up(self):
        # The RS reduced-obs FMB chain's PPO yaml trains only the critic for its first
        # policy_update_after updates, and dex-rl's PPO refuses a warm-up as long
        # as the run (policy_update_after must be below num_updates). The twin
        # may not restate the key (tests/program/test_recipes.py), so the smoke
        # reads it off the yaml and writes it as 0; the minibatch keys beside it
        # keep the smoke env count, and the BC stage's yaml has no warm-up.
        recipe = load_recipe("configs/train/insertion/rizon_sharpa_insertion_posttrain_fmb.yaml")
        bc, ppo = recipe.stages
        agent_yaml = load_yaml(REPO_ROOT / ppo.cli_args["config_path"])
        dotted = _dotted_keys(agent_yaml)
        warm_up = [key for key in dotted if key.rsplit(".", 1)[-1] == "policy_update_after"]
        self.assertEqual(warm_up, ["algo_cfg.policy_update_after"])
        self.assertGreaterEqual(agent_yaml["algo_cfg"]["policy_update_after"], launch.SMOKE_ITERS)
        self.assertNotIn("algo_cfg.policy_update_after", ppo.hydra_args)
        minibatch = [key for key in dotted if key.rsplit(".", 1)[-1] in launch._SMOKE_SHRINK_KEYS]

        self.assertEqual(
            sorted(launch.smoke_overrides(recipe, ppo)),
            sorted(
                [
                    f"algo_cfg.num_updates={launch.SMOKE_ITERS}",
                    f"--num_envs={launch.SMOKE_ENVS}",
                    "--no-wandb",
                    "--wandb_project=smoke",
                    *(f"{key}={launch.SMOKE_ENVS}" for key in minibatch),
                    f"{warm_up[0]}=0",
                ]
            ),
        )
        from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

        cmd = build_command(recipe, num_gpus=1, passthrough=[], smoke=True, stage=ppo)

        resolved = load_dex_rl_cfg(
            config_path=str(REPO_ROOT / ppo.cli_args["config_path"]),
            algorithm=ppo.cli_args["algorithm"],
            extra_args=cmd[2:],
        )["algo_cfg"]
        self.assertEqual((resolved["policy_update_after"], resolved["num_updates"]), (0, 2))

        bc_cmd = build_command(recipe, num_gpus=1, passthrough=[], smoke=True, stage=bc)
        self.assertEqual([t for t in bc_cmd if "policy_update_after" in t], [])

    def test_dex_rl_program_smoke_writes_no_warm_up_the_agent_yaml_lacks(self):
        # No lift agent yaml spells policy_update_after: the lift smoke stays
        # as it was, with no warm-up override at all.
        recipe = load_recipe("configs/train/lift/kuka_allegro_lift_teacher.yaml")
        self.assertNotIn(
            "policy_update_after",
            [
                key.rsplit(".", 1)[-1]
                for key in _dotted_keys(load_yaml(REPO_ROOT / recipe.cli_args["config_path"]))
            ],
        )
        cmd = build_command(recipe, num_gpus=1, passthrough=[], smoke=True)
        self.assertEqual([t for t in cmd if "policy_update_after" in t], [])

    def test_dex_rl_program_smoke_zeroes_a_recipe_moved_warm_up_once(self):
        # A recipe that moves the warm-up keeps the hydra path: its value is
        # zeroed once, the zero replacing the recipe's own (build_command drops
        # a recipe token a trailing override shadows), and the yaml's same key
        # adds no duplicate.
        with tempfile.TemporaryDirectory() as tmpdir:
            recipe_dir = Path(tmpdir) / "configs" / "train"
            agent_yaml = Path(tmpdir) / "agent.yaml"
            agent_yaml.write_text("algo_cfg:\n  minibatch_size: 24576\n  policy_update_after: 20\n")
            recipe = make_recipe(
                path=recipe_dir / "recipe.yaml",
                cli_args={"algorithm": "ppo", "config_path": str(agent_yaml)},
                hydra_args={"algo_cfg.policy_update_after": 5},
            )
            with patch.object(launch, "RECIPE_DIR", recipe_dir):
                cmd = build_command(recipe, num_gpus=1, passthrough=[], smoke=True)
        self.assertEqual(
            [t for t in cmd if t.startswith("algo_cfg.policy_update_after=")],
            ["algo_cfg.policy_update_after=0"],
        )
        self.assertIn(f"algo_cfg.minibatch_size={launch.SMOKE_ENVS}", cmd)


class TestRequiredValues(unittest.TestCase):
    """The ??? marker is rendered verbatim by the launcher; the entrypoint refuses it."""

    def test_launcher_renders_marker_verbatim(self):
        recipe = make_recipe(
            cli_args={"algorithm": "dagger", "teacher_ckpt": "???"},
            hydra_args={"++pbt.policy_idx": "???"},
        )
        cmd = build_command(recipe, num_gpus=1, passthrough=[])
        self.assertIn("--teacher_ckpt=???", cmd)
        self.assertIn("++pbt.policy_idx=???", cmd)


class TestJobDirs(unittest.TestCase):
    def test_extracts_dex_rl_pbt_workspace(self):
        self.assertEqual(
            job_dirs(["python", "pbt.workspace=/mnt/ws/dex_rl_pbt"]),
            [Path("/mnt/ws/dex_rl_pbt")],
        )

    def test_relative_workspace_resolves_against_the_repo_root(self):
        self.assertEqual(
            job_dirs(["python", "pbt.workspace=logs/ws"]),
            [REPO_ROOT / "logs/ws"],
        )

    def test_creates_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "pbt_shared"
            prepare_job_dirs([f"pbt.workspace={target}"])
            self.assertTrue(target.is_dir())

    def test_sudo_fallback_then_unwritable_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "root_owned" / "ws"
            with patch.object(launch.os, "makedirs", side_effect=PermissionError):
                with patch.object(launch.subprocess, "run") as sudo_run:
                    with self.assertRaisesRegex(RecipeError, "not writable"):
                        prepare_job_dirs([f"pbt.workspace={target}"])
            sudo_argv = sudo_run.call_args.args[0]
            self.assertEqual(sudo_argv[:4], ["sudo", "-n", "install", "-d"])
            self.assertEqual(sudo_argv[-1], str(target))


class TestRunTraining(unittest.TestCase):
    def test_success_needs_no_retry(self) -> None:
        with patch.object(
            launch.subprocess,
            "run",
            side_effect=training_outcomes([0]),
        ) as run:
            self.assertEqual(run_training(["train"], retries=3), 0)
        self.assertEqual(run.call_count, 1)

    def test_exit_zero_without_completion_sentinel_is_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            command, _, _ = dex_rl_pbt_fixture(Path(tmp))
            with patch.object(launch.subprocess, "run", return_value=Mock(returncode=0)):
                self.assertEqual(run_training(command, retries=0), 1)

    def test_non_pbt_exit_zero_without_completion_sentinel_is_failure(self) -> None:
        # Kit's fast shutdown can end a crashed worker with status 0; only the
        # entrypoint's sentinel proves main returned.
        command = [
            sys.executable, "-m", "torch.distributed.run", "--nnodes=1", "--nproc_per_node=2",
            launch.TRAINING_ENTRYPOINT, "--multi_gpu",
        ]  # fmt: skip

        def rank_zero_only(cmd, cwd=None, env=None):
            del cmd, cwd
            mark_training_complete(env)
            return Mock(returncode=0)

        with (
            patch.object(launch.time, "sleep"),
            patch.object(launch, "latest_checkpoint", return_value=None),
            patch.object(launch.subprocess, "run", side_effect=rank_zero_only) as run,
        ):
            self.assertEqual(run_training(command, retries=0), 1)
        self.assertEqual(run.call_count, 1)

    def test_completion_sentinel_is_removed_before_each_attempt(self) -> None:
        calls = 0

        def stale_after_failure(cmd, cwd=None, env=None):
            nonlocal calls
            del cmd, cwd
            calls += 1
            if calls == 1:
                mark_training_complete(env)
                return Mock(returncode=7)
            return Mock(returncode=0)

        with tempfile.TemporaryDirectory() as tmp, patch.object(launch.time, "sleep"):
            command, _, _ = dex_rl_pbt_fixture(Path(tmp))
            with patch.object(launch, "latest_checkpoint", return_value=None):
                with patch.object(launch.subprocess, "run", side_effect=stale_after_failure):
                    self.assertEqual(
                        run_training(command, retries=1),
                        1,
                    )

    def test_required_training_environment_overrides_parent_process(self) -> None:
        parent_environment = {
            "CUDA_DEVICE_ORDER": "FASTEST_FIRST",
            "NCCL_CUMEM_ENABLE": "1",
            "PATH": "/usr/bin",
            launch.PBT_RESTART_FILE_ENV: "/tmp/stale-restart.yaml",
            launch.COMPLETED_FILE_ENV: "/tmp/stale-completion",
        }
        with patch.dict(launch.os.environ, parent_environment, clear=True):
            with patch.object(
                launch.subprocess,
                "run",
                side_effect=training_outcomes([0]),
            ) as run:
                self.assertEqual(run_training(["train"], retries=0), 0)

        child_environment = run.call_args.kwargs["env"]
        self.assertEqual(child_environment["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(child_environment["NCCL_CUMEM_ENABLE"], "0")
        self.assertEqual(child_environment["PATH"], "/usr/bin")
        self.assertNotEqual(
            child_environment[launch.PBT_RESTART_FILE_ENV],
            "/tmp/stale-restart.yaml",
        )
        self.assertNotEqual(child_environment[launch.COMPLETED_FILE_ENV], "/tmp/stale-completion")

    def test_dex_rl_retry_uses_resume_flag_and_wins_precedence(self) -> None:
        with patch.object(launch.time, "sleep") as sleep:
            with patch.object(launch, "latest_checkpoint", return_value="/logs/nn/last_ep_5.pth"):
                with patch.object(
                    launch.subprocess,
                    "run",
                    side_effect=training_outcomes([1, 0]),
                ) as run:
                    self.assertEqual(
                        run_training(
                            ["train", "--resume=/logs/nn/last_ep_1.pth"],
                            retries=3,
                        ),
                        0,
                    )
        self.assertEqual(run.call_count, 2)
        retry_cmd = run.call_args.args[0]
        self.assertEqual(
            retry_cmd,
            ["train", "--resume=/logs/nn/last_ep_1.pth", "--resume=/logs/nn/last_ep_5.pth"],
        )
        sleep.assert_called_once()

    def test_zero_retries_preserves_first_exit_code_without_checkpoint_lookup(self) -> None:
        with patch.object(launch, "latest_checkpoint") as checkpoint:
            with patch.object(launch.subprocess, "run", return_value=Mock(returncode=9)) as run:
                self.assertEqual(run_training(["train"], retries=0), 9)
        self.assertEqual(run.call_count, 1)
        checkpoint.assert_not_called()

    def test_retries_exhausted_propagates_exit_code(self) -> None:
        with patch.object(launch.time, "sleep"):
            with patch.object(launch, "latest_checkpoint", return_value=None):
                with patch.object(launch.subprocess, "run", return_value=Mock(returncode=7)) as run:
                    self.assertEqual(
                        run_training(["train"], retries=2),
                        7,
                    )
        self.assertEqual(run.call_count, 3)
        # Nothing saved yet: every relaunch is from scratch.
        self.assertEqual(run.call_args.args[0], ["train"])

    def test_retry_preparation_error_preserves_training_failure(self) -> None:
        checkpoint = "/logs/dex_rl/run/nn/last_2.pth"
        permission_error = PermissionError(13, "Permission denied", checkpoint)
        with patch.object(launch, "latest_checkpoint", side_effect=permission_error):
            with patch.object(launch.subprocess, "run", return_value=Mock(returncode=23)):
                with self.assertRaisesRegex(
                    RuntimeError,
                    rf"training exited 23.*{checkpoint}",
                ) as raised:
                    run_training(["train"], retries=1)
        self.assertIsInstance(raised.exception.__cause__, PermissionError)

    def test_latest_checkpoint_picks_newest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            older = Path(tmp) / "logs/dex_rl/x/run1/nn/last_ep_1.pth"
            newer = Path(tmp) / "logs/dex_rl/x/run2/nn/last_ep_2.pth"
            for i, path in enumerate((older, newer)):
                write_complete_checkpoint(path)
                launch.os.utime(path, (1000 + i, 1000 + i))
            with patch.object(launch, "REPO_ROOT", Path(tmp)):
                self.assertEqual(latest_checkpoint(since=0), str(newer))

    def test_latest_checkpoint_breaks_timestamp_ties_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "logs/dex_rl/x/a/nn/last_1.pth"
            second = Path(tmp) / "logs/dex_rl/x/b/nn/last_2.pth"
            for path in (first, second):
                write_complete_checkpoint(path)
                launch.os.utime(path, ns=(1_000_000_000, 1_000_000_000))
            with patch.object(launch, "REPO_ROOT", Path(tmp)):
                self.assertEqual(latest_checkpoint(since=0), str(second))

    def test_latest_checkpoint_ignores_previous_runs(self):
        # A crash before the first save must not resume from a checkpoint
        # an older run left in this checkout.
        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / "logs/dex_rl/x/old_run/nn/last_ep_9.pth"
            write_complete_checkpoint(stale)
            launch.os.utime(stale, (1000, 1000))
            with patch.object(launch, "REPO_ROOT", Path(tmp)):
                self.assertIsNone(latest_checkpoint(since=2000))

    def test_latest_checkpoint_none_without_saves(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(launch, "REPO_ROOT", Path(tmp)):
                self.assertIsNone(latest_checkpoint(since=0))

    def test_latest_checkpoint_skips_incomplete_newest_for_complete_previous(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            complete = Path(tmp) / "logs/dex_rl/x/run/nn/last_1.pth"
            incomplete = Path(tmp) / "logs/dex_rl/x/run/nn/last_2.pth"
            write_complete_checkpoint(complete)
            incomplete.write_bytes(b"PK\x03\x04unfinished")
            launch.os.utime(complete, (1000, 1000))
            launch.os.utime(incomplete, (1001, 1001))
            stdout = io.StringIO()
            with patch.object(launch, "REPO_ROOT", Path(tmp)):
                with contextlib.redirect_stdout(stdout):
                    self.assertEqual(latest_checkpoint(since=0), str(complete))
            self.assertIn(f"ignoring incomplete checkpoint: {incomplete}", stdout.getvalue())

    def test_latest_checkpoint_rejects_unknown_file_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "logs/dex_rl/x/run/nn/last_1.pth"
            invalid.parent.mkdir(parents=True)
            invalid.write_bytes(b"not a torch checkpoint")
            with patch.object(launch, "REPO_ROOT", Path(tmp)):
                with self.assertRaisesRegex(
                    RecipeError,
                    rf"unsupported checkpoint format: {invalid}",
                ):
                    latest_checkpoint(since=0)

    def test_latest_checkpoint_propagates_unreadable_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            unreadable = Path(tmp) / "logs/dex_rl/x/run/nn/last_1.pth"
            write_complete_checkpoint(unreadable)
            error = PermissionError(13, "Permission denied", str(unreadable))
            with patch.object(launch, "REPO_ROOT", Path(tmp)):
                with patch.object(Path, "open", autospec=True, side_effect=error):
                    with self.assertRaises(PermissionError) as raised:
                        latest_checkpoint(since=0)
            self.assertEqual(raised.exception.filename, str(unreadable))

    def test_latest_checkpoint_rejects_zip_without_torch_members(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "logs/dex_rl/x/run/nn/last_1.pth"
            invalid.parent.mkdir(parents=True)
            with zipfile.ZipFile(invalid, "w") as archive:
                archive.writestr("metadata.json", b"{}")
            with patch.object(launch, "REPO_ROOT", Path(tmp)):
                with self.assertRaisesRegex(RecipeError, "unsupported checkpoint format"):
                    latest_checkpoint(since=0)

    def test_latest_checkpoint_accepts_explicit_archive_directory_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "logs/dex_rl/x/run/nn/last_1.pth"
            write_complete_checkpoint(checkpoint)
            with zipfile.ZipFile(checkpoint, "a") as archive:
                archive.writestr("checkpoint/", b"")
                archive.writestr("checkpoint/data/", b"")
            with patch.object(launch, "REPO_ROOT", Path(tmp)):
                self.assertEqual(latest_checkpoint(since=0), str(checkpoint))

    def test_latest_checkpoint_accepts_current_torch_save_and_skips_truncated_copy(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            complete = Path(tmp) / "logs/dex_rl/x/run/nn/last_1.pth"
            incomplete = Path(tmp) / "logs/dex_rl/x/run/nn/last_2.pth"
            complete.parent.mkdir(parents=True)
            torch.save({"weight": torch.tensor([1.0])}, complete)
            archive_bytes = complete.read_bytes()
            incomplete.write_bytes(archive_bytes[: len(archive_bytes) // 2])
            launch.os.utime(complete, (1000, 1000))
            launch.os.utime(incomplete, (1001, 1001))

            stdout = io.StringIO()
            with patch.object(launch, "REPO_ROOT", Path(tmp)):
                with contextlib.redirect_stdout(stdout):
                    self.assertEqual(latest_checkpoint(since=0), str(complete))

            self.assertIn(f"ignoring incomplete checkpoint: {incomplete}", stdout.getvalue())

    def test_latest_checkpoint_rejects_corrupt_completed_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            invalid = Path(tmp) / "logs/dex_rl/x/run/nn/last_1.pth"
            write_complete_checkpoint(invalid)
            contents = bytearray(invalid.read_bytes())
            central_directory = contents.index(b"PK\x01\x02")
            contents[central_directory : central_directory + 4] = b"PX\x01\x02"
            invalid.write_bytes(contents)
            with patch.object(launch, "REPO_ROOT", Path(tmp)):
                with self.assertRaisesRegex(
                    RecipeError,
                    rf"corrupt checkpoint archive: {invalid}",
                ):
                    latest_checkpoint(since=0)


DEX_RL_PBT_REQUEST = {
    "new_params": {"algo_cfg.gamma": 0.995},
    "checkpoint": "/shared/003/restart_checkpoints/restart_checkpoint.pth",
    "experiment_name": "dex-rl-policy_3",
    "pbt_state": {
        "restart_serial": 1,
        "generation": 4,
        "population_steps": 2_500_000_000,
        "parent_policy_idx": 7,
        "exploit_token": "exploit-4",
        "training_update": 1234,
    },
}


def dex_rl_pbt_fixture(workspace: Path) -> tuple[list[str], dict[str, object], Path]:
    """Return a valid supervisor command, restart request, and donor pin."""
    pin = workspace / "003" / "restart_checkpoints" / "restart_checkpoint.pth"
    write_complete_checkpoint(pin)
    command = [
        "train",
        "pbt.policy_idx=3",
        "pbt.population_id=test-population",
        f"pbt.workspace={workspace}",
    ]
    request = yaml.safe_load(yaml.safe_dump(DEX_RL_PBT_REQUEST))
    request["checkpoint"] = str(pin)
    return command, request, pin


class TestConsumePbtRestart(unittest.TestCase):
    def test_missing_file_returns_none(self):
        self.assertIsNone(consume_pbt_restart("/nonexistent/restart.yaml"))

    def test_reads_and_removes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "restart.yaml"
            path.write_text(yaml.safe_dump({"checkpoint": "/a.pth"}))
            self.assertEqual(consume_pbt_restart(str(path)), {"checkpoint": "/a.pth"})
            self.assertFalse(path.exists())

    def test_unreadable_request_is_still_consumed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "restart.yaml"
            path.write_text("{unclosed")
            with self.assertRaises(yaml.YAMLError):
                consume_pbt_restart(str(path))
            self.assertFalse(path.exists())


class TestPbtRestartCommand(unittest.TestCase):
    def test_dex_rl_restart_restores_donor_clock_and_forwards_restart_serial(self):
        cmd = [
            "python",
            "scripts/rl/train.py",
            "--experiment_name=old",
            "--resume=/stale.pth",
            "algo_cfg.gamma=0.99",
            "pbt.policy_idx=3",
            "pbt.workspace=/shared/pbt",
            "pbt.generation=2",
            "pbt.population_steps=100",
            "pbt.parent_policy_idx=1",
            "pbt.restart_serial=0",
        ]
        rebuilt = pbt_restart_command(cmd, DEX_RL_PBT_REQUEST)
        self.assertNotIn("--experiment_name=old", rebuilt)
        self.assertNotIn("--resume=/stale.pth", rebuilt)
        self.assertNotIn("algo_cfg.gamma=0.99", rebuilt)
        self.assertIn("pbt.policy_idx=3", rebuilt)
        self.assertIn("pbt.workspace=/shared/pbt", rebuilt)
        self.assertIn("--experiment_name=dex-rl-policy_3", rebuilt)
        self.assertIn(
            "--resume=/shared/003/restart_checkpoints/restart_checkpoint.pth",
            rebuilt,
        )
        self.assertIn("pbt.generation=4", rebuilt)
        self.assertIn("pbt.restart_serial=1", rebuilt)
        self.assertIn("pbt.population_steps=2500000000", rebuilt)
        self.assertIn("pbt.parent_policy_idx=7", rebuilt)
        self.assertIn("pbt.exploit_token=exploit-4", rebuilt)
        self.assertIn("pbt.training_update=1234", rebuilt)
        self.assertIn("algo_cfg.gamma=0.995", rebuilt)
        self.assertNotIn("--release_checkpoint_after_restore", rebuilt)

    def test_dex_rl_restart_removes_two_token_resume_and_experiment(self):
        rebuilt = pbt_restart_command(
            [
                "train",
                "--resume",
                "/stale.pth",
                "--experiment_name",
                "stale-name",
                "--seed",
                "7",
            ],
            DEX_RL_PBT_REQUEST,
        )
        self.assertNotIn("/stale.pth", rebuilt)
        self.assertNotIn("stale-name", rebuilt)
        self.assertIn("--seed", rebuilt)
        self.assertIn("7", rebuilt)

    def test_dex_rl_restart_renders_a_missing_parent_as_hydra_null(self):
        request = yaml.safe_load(yaml.safe_dump(DEX_RL_PBT_REQUEST))
        request["pbt_state"]["parent_policy_idx"] = None
        rebuilt = pbt_restart_command(["train"], request)
        self.assertIn("pbt.parent_policy_idx=null", rebuilt)
        self.assertNotIn("pbt.parent_policy_idx=None", rebuilt)


class TestRunTrainingPbtRestart(unittest.TestCase):
    def test_dex_rl_exploit_resets_lineage_crash_retry_budget(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            command, request, pin = dex_rl_pbt_fixture(Path(temp_dir))
            calls = []

            def run(cmd, cwd=None, env=None):
                calls.append(list(cmd))
                if len(calls) == 2:
                    write_complete_checkpoint(pin)
                    Path(env[launch.PBT_RESTART_FILE_ENV]).write_text(yaml.safe_dump(request))
                returncode = [1, 0, 1, 0][len(calls) - 1]
                if len(calls) == 4:
                    mark_training_complete(env)
                return Mock(returncode=returncode)

            with (
                patch.object(launch.time, "sleep"),
                patch.object(launch, "latest_checkpoint", return_value=None),
                patch.object(launch.subprocess, "run", side_effect=run),
            ):
                self.assertEqual(run_training(command, retries=1), 0)

            self.assertEqual(len(calls), 4)
            self.assertIn("algo_cfg.gamma=0.995", calls[2])
            self.assertIn("algo_cfg.gamma=0.995", calls[3])

    def test_dex_rl_restart_honored_even_after_nonzero_exit(self):
        # The request is written before the ranks exit; a rank crashing during
        # the exit dance must not turn a decided mutation into a plain retry.
        with tempfile.TemporaryDirectory() as temp_dir:
            command, request, pin = dex_rl_pbt_fixture(Path(temp_dir))
            calls = []

            def run(cmd, cwd=None, env=None):
                calls.append(list(cmd))
                if len(calls) == 1:
                    write_complete_checkpoint(pin)
                    Path(env[launch.PBT_RESTART_FILE_ENV]).write_text(yaml.safe_dump(request))
                    return Mock(returncode=1)
                mark_training_complete(env)
                return Mock(returncode=0)

            with patch.object(launch.subprocess, "run", side_effect=run):
                self.assertEqual(run_training(command, retries=0), 0)

            self.assertEqual(len(calls), 2)
            self.assertIn("algo_cfg.gamma=0.995", calls[1])

    def test_dex_rl_immediate_crash_retries_from_pinned_donor(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            command, request, pin = dex_rl_pbt_fixture(Path(temp_dir))
            checkpoint_bytes = pin.read_bytes()
            calls = []

            def run(cmd, cwd=None, env=None):
                calls.append(list(cmd))
                if len(calls) == 1:
                    pin.write_bytes(checkpoint_bytes)
                    Path(env[launch.PBT_RESTART_FILE_ENV]).write_text(yaml.safe_dump(request))
                    mark_training_complete(env)
                    return Mock(returncode=0)
                returncode = 1 if len(calls) == 2 else 0
                if returncode == 0:
                    mark_training_complete(env)
                return Mock(returncode=returncode)

            with patch.object(launch.time, "time", side_effect=[100.0, 200.0]):
                with patch.object(launch.time, "sleep"):
                    with patch.object(launch, "latest_checkpoint", return_value=None) as latest:
                        with patch.object(launch.subprocess, "run", side_effect=run):
                            self.assertEqual(
                                run_training(command, retries=1),
                                0,
                            )

            latest.assert_called_once_with(since=200.0, root=REPO_ROOT / "logs/dex_rl", accept=ANY)
            donor_resume = f"--resume={pin}"
            self.assertIn(donor_resume, calls[1])
            self.assertIn(donor_resume, calls[2])
            self.assertIn("algo_cfg.gamma=0.995", calls[2])
            self.assertFalse(pin.exists())

    def test_dex_rl_rejects_repeated_restart_serial_instead_of_a_fixed_cap(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, request, _ = dex_rl_pbt_fixture(workspace)
            second_pin = workspace / "003" / "restart_checkpoints" / "restart_second.pth"
            write_complete_checkpoint(second_pin)
            second_request = yaml.safe_load(yaml.safe_dump(request))
            second_request["checkpoint"] = str(second_pin)
            second_request["pbt_state"]["exploit_token"] = "another-token"
            calls = 0

            def repeat_generation(cmd, cwd=None, env=None):
                nonlocal calls
                calls += 1
                selected_request = request if calls == 1 else second_request
                write_complete_checkpoint(Path(selected_request["checkpoint"]))
                Path(env[launch.PBT_RESTART_FILE_ENV]).write_text(yaml.safe_dump(selected_request))
                return Mock(returncode=0)

            with patch.object(launch.subprocess, "run", side_effect=repeat_generation):
                with self.assertRaisesRegex(RuntimeError, "non-increasing restart_serial"):
                    run_training(command, retries=0)

    def test_dex_rl_allows_donor_clock_regression_when_restart_serial_increases(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, request, _ = dex_rl_pbt_fixture(workspace)
            command += [
                "pbt.generation=3",
                "pbt.population_steps=2600000000",
                "pbt.training_update=1300",
                "pbt.restart_serial=0",
            ]
            request["pbt_state"].update(
                {
                    "generation": 1,
                    "population_steps": 200_000_000,
                    "training_update": 100,
                }
            )
            calls = 0

            def request_regression(cmd, cwd=None, env=None):
                nonlocal calls
                calls += 1
                write_complete_checkpoint(Path(request["checkpoint"]))
                if calls == 1:
                    Path(env[launch.PBT_RESTART_FILE_ENV]).write_text(yaml.safe_dump(request))
                else:
                    mark_training_complete(env)
                return Mock(returncode=0)

            with patch.object(launch.subprocess, "run", side_effect=request_regression):
                self.assertEqual(run_training(command, retries=0), 0)

    def test_dex_rl_releases_active_pin_after_training_finishes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            pin_dir = workspace / "003" / "restart_checkpoints"
            pin_dir.mkdir(parents=True)
            pin = pin_dir / "restart_test.pth"
            write_complete_checkpoint(pin)
            request = {**DEX_RL_PBT_REQUEST, "checkpoint": str(pin)}
            calls = 0

            def finish_after_restart(cmd, cwd=None, env=None):
                nonlocal calls
                calls += 1
                if calls == 1:
                    write_complete_checkpoint(pin)
                    Path(env[launch.PBT_RESTART_FILE_ENV]).write_text(yaml.safe_dump(request))
                mark_training_complete(env)
                return Mock(returncode=0)

            with patch.object(launch.subprocess, "run", side_effect=finish_after_restart):
                self.assertEqual(
                    run_training(
                        [
                            "train",
                            "pbt.policy_idx=3",
                            "pbt.population_id=test-population",
                            f"pbt.workspace={workspace}",
                        ],
                        retries=0,
                    ),
                    0,
                )

            self.assertFalse(pin.exists())

    def test_dex_rl_supervisor_recovers_mutations_after_outer_restart(self) -> None:
        from dex_rl.utils.dex_rl_cfg import apply_dex_rl_overrides

        for prefixes in (("", "", ""), ("+", "+", "+"), ("++", "++", "++"), ("+", "", "++")):
            with self.subTest(prefixes=prefixes), tempfile.TemporaryDirectory() as temp_dir:
                workspace = Path(temp_dir)
                command, request, pin = dex_rl_pbt_fixture(workspace)
                command = [command[0]] + [
                    prefix + token for prefix, token in zip(prefixes, command[1:], strict=True)
                ]
                first_calls = 0

                def fail_after_exploit(cmd, cwd=None, env=None):
                    nonlocal first_calls
                    cfg = {
                        "pbt": {"workspace": "???", "policy_idx": "???", "population_id": "???"},
                        "algo_cfg": {"gamma": 0.99},
                    }
                    apply_dex_rl_overrides(cfg, cmd)
                    expected_pbt = {
                        "workspace": str(workspace),
                        "policy_idx": 3,
                        "population_id": "test-population",
                    }
                    if first_calls:
                        expected_pbt.update(request["pbt_state"])
                    self.assertEqual(cfg["pbt"], expected_pbt)
                    first_calls += 1
                    if first_calls == 1:
                        write_complete_checkpoint(pin)
                        Path(env[launch.PBT_RESTART_FILE_ENV]).write_text(yaml.safe_dump(request))
                        return Mock(returncode=0)
                    return Mock(returncode=17)

                with patch.object(launch.subprocess, "run", side_effect=fail_after_exploit):
                    self.assertEqual(
                        run_training(command, retries=0),
                        17,
                    )

                state_file = workspace / "003" / "supervisor.yaml"
                self.assertTrue(state_file.is_file())
                self.assertTrue(pin.is_file())

                recovered_commands = []

                def finish_recovered(cmd, cwd=None, env=None):
                    recovered_commands.append(list(cmd))
                    mark_training_complete(env)
                    return Mock(returncode=0)

                with patch.object(launch.subprocess, "run", side_effect=finish_recovered):
                    self.assertEqual(
                        run_training(command, retries=0),
                        0,
                    )

                self.assertIn(f"--resume={pin}", recovered_commands[0])
                self.assertIn("algo_cfg.gamma=0.995", recovered_commands[0])
                self.assertIn("pbt.generation=4", recovered_commands[0])
                self.assertFalse(state_file.exists())
                self.assertFalse(pin.exists())

    def test_dex_rl_identity_uses_last_override_across_prefix_spellings(self) -> None:
        from dex_rl.utils.dex_rl_cfg import apply_dex_rl_overrides

        for old_prefix, new_prefix in (("", "++"), ("++", ""), ("+", "++")):
            with (
                self.subTest(prefixes=(old_prefix, new_prefix)),
                tempfile.TemporaryDirectory() as tmp,
            ):
                workspace = Path(tmp)
                command, _, pin = dex_rl_pbt_fixture(workspace)
                command = [
                    "train",
                    f"{old_prefix}pbt.workspace={workspace / 'old'}",
                    f"{old_prefix}pbt.policy_idx=9",
                    f"{old_prefix}pbt.population_id=old-population",
                ] + [new_prefix + token for token in command[1:]]

                supervisor = PbtSupervisor(command)
                self.assertTrue(supervisor.enabled)
                self.assertEqual(supervisor.workspace, workspace.resolve())
                self.assertEqual(supervisor.policy_idx, 3)
                self.assertEqual(supervisor.population_id, "test-population")
                self.assertEqual(validated_restart_pin(command, str(pin)), pin.resolve())

                foreign_pin = workspace / "009" / "restart_checkpoints" / "restart_other.pth"
                write_complete_checkpoint(foreign_pin)
                with self.assertRaisesRegex(RecipeError, "outside"):
                    validated_restart_pin(command, str(foreign_pin))
                self.assertTrue(foreign_pin.is_file())

                def finish_training(cmd, cwd=None, env=None):
                    cfg = {
                        "pbt": {"workspace": "???", "policy_idx": "???", "population_id": "???"},
                        "algo_cfg": {"gamma": 0.99},
                    }
                    apply_dex_rl_overrides(cfg, cmd)
                    self.assertEqual(
                        cfg["pbt"],
                        {
                            "workspace": str(workspace),
                            "policy_idx": 3,
                            "population_id": "test-population",
                        },
                    )
                    mark_training_complete(env)
                    return Mock(returncode=0)

                with patch.object(launch.subprocess, "run", side_effect=finish_training):
                    self.assertEqual(run_training(command, retries=0), 0)

    def test_dex_rl_supervisor_rejects_incomplete_prefixed_identity(self) -> None:
        for prefix in ("+", "++"):
            with self.subTest(prefix=prefix):
                with self.assertRaisesRegex(RecipeError, "identity is incomplete"):
                    PbtSupervisor(["train", f"{prefix}pbt.workspace=/shared"])

    def test_swallowed_zero_does_not_complete_dex_rl_supervisor(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, _, _ = dex_rl_pbt_fixture(workspace)
            with patch.object(
                launch.subprocess,
                "run",
                return_value=Mock(returncode=0),
            ):
                self.assertEqual(
                    run_training(command, retries=0),
                    1,
                )
            self.assertFalse((workspace / "003" / "completed.yaml").exists())

    def test_dex_rl_pbt_requires_every_torchrun_rank_to_complete(self) -> None:
        for finished_rank in (0, 1):
            with self.subTest(finished_rank=finished_rank), tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp)
                identity, _, _ = dex_rl_pbt_fixture(workspace)
                command = build_command(
                    make_recipe(cli_args={}, hydra_args={}),
                    num_gpus=2,
                    passthrough=identity[1:],
                )

                def finish_one_rank(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> Mock:
                    completed_file = env[launch.COMPLETED_FILE_ENV]
                    Path(f"{completed_file}.{finished_rank}").touch()
                    # The former shared marker cannot prove the other rank finished.
                    Path(completed_file).touch()
                    return Mock(returncode=0)

                with patch.object(launch.subprocess, "run", side_effect=finish_one_rank):
                    self.assertEqual(run_training(command, retries=0), 1)
                self.assertFalse((workspace / "003" / "completed.yaml").exists())

    def test_dex_rl_pbt_clears_rank_completion_before_each_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            identity, _, _ = dex_rl_pbt_fixture(workspace)
            command = build_command(
                make_recipe(cli_args={}, hydra_args={}),
                num_gpus=2,
                passthrough=identity[1:],
            )
            child_attempts = 0

            def finish_complementary_ranks(
                cmd: list[str], *, cwd: Path, env: dict[str, str]
            ) -> Mock:
                nonlocal child_attempts
                completed_file = env[launch.COMPLETED_FILE_ENV]
                finished_rank = 1 - child_attempts
                Path(f"{completed_file}.{finished_rank}").touch()
                Path(completed_file).touch()
                child_attempts += 1
                return Mock(returncode=17 if child_attempts == 1 else 0)

            with (
                patch.object(launch.subprocess, "run", side_effect=finish_complementary_ranks),
                patch.object(launch, "latest_checkpoint", return_value=None),
                patch.object(launch.time, "sleep"),
            ):
                self.assertEqual(run_training(command, retries=1), 1)
            self.assertEqual(child_attempts, 2)
            self.assertFalse((workspace / "003" / "completed.yaml").exists())

    def test_dex_rl_pbt_completes_when_all_torchrun_ranks_finish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            identity, _, _ = dex_rl_pbt_fixture(workspace)
            command = build_command(
                make_recipe(cli_args={}, hydra_args={}),
                num_gpus=3,
                passthrough=identity[1:],
            )

            def finish_all_ranks(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> Mock:
                for rank in range(3):
                    Path(f"{env[launch.COMPLETED_FILE_ENV]}.{rank}").touch()
                return Mock(returncode=0)

            with patch.object(launch.subprocess, "run", side_effect=finish_all_ranks):
                self.assertEqual(run_training(command, retries=0), 0)
            self.assertTrue((workspace / "003" / "completed.yaml").is_file())

    def test_dex_rl_completed_workspace_does_not_relaunch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            command, _, _ = dex_rl_pbt_fixture(Path(temp_dir))
            with patch.object(
                launch.subprocess,
                "run",
                side_effect=training_outcomes([0]),
            ) as first_run:
                self.assertEqual(run_training(command, retries=0), 0)
                first_run.assert_called_once()

            with patch.object(launch.subprocess, "run") as second_run:
                self.assertEqual(run_training(command, retries=0), 0)
                second_run.assert_not_called()

    def test_dex_rl_supervisor_rejects_a_duplicate_live_parent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            command, _, _ = dex_rl_pbt_fixture(Path(temp_dir))
            first = PbtSupervisor(command)
            second = PbtSupervisor(command)
            with first:
                with self.assertRaisesRegex(RuntimeError, "live supervisor"):
                    second.__enter__()

    def test_dex_rl_supervisor_validates_before_durable_commit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            command, request, pin = dex_rl_pbt_fixture(Path(temp_dir))
            request["wandb_run_id"] = ""
            supervisor = PbtSupervisor(command)
            with supervisor:
                write_complete_checkpoint(pin)
                with self.assertRaisesRegex(RecipeError, "wandb_run_id"):
                    supervisor.commit(request, pin)
                self.assertFalse(supervisor.state_file.exists())
                self.assertIsNone(supervisor.active_request)
            pin.unlink(missing_ok=True)

    def test_dex_rl_supervisor_fsyncs_new_pin_directory_entry(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, _, _ = dex_rl_pbt_fixture(workspace)
            source = workspace / "source.pth"
            write_complete_checkpoint(source)
            supervisor = PbtSupervisor(command)
            with supervisor:
                pin_dir = workspace / "003" / "restart_checkpoints"
                pin_dir.rmdir()
                fsynced = []
                with patch.object(
                    supervisor,
                    "_fsync_directory",
                    side_effect=lambda path: fsynced.append(path),
                ):
                    pinned = supervisor._pin_checkpoint(source)
                self.assertTrue(pinned.is_file())
                self.assertEqual(
                    fsynced,
                    [workspace / "003", pin_dir],
                )
                pinned.unlink()

    def test_dex_rl_supervisor_removes_pin_when_post_rename_fsync_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, _, _ = dex_rl_pbt_fixture(workspace)
            source = workspace / "source.pth"
            write_complete_checkpoint(source)
            supervisor = PbtSupervisor(command)
            with supervisor:
                pin_dir = workspace / "003" / "restart_checkpoints"
                original_fsync_directory = supervisor._fsync_directory

                def fail_pin_directory_fsync(path):
                    if Path(path) == pin_dir:
                        raise OSError("injected pin directory fsync failure")
                    original_fsync_directory(path)

                with patch.object(
                    supervisor,
                    "_fsync_directory",
                    side_effect=fail_pin_directory_fsync,
                ):
                    with self.assertRaisesRegex(OSError, "pin directory fsync failure"):
                        supervisor._pin_checkpoint(source)
                self.assertEqual(list(pin_dir.iterdir()), [])

    def test_dex_rl_supervisor_prunes_only_unreferenced_crash_window_pins(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, request, active_pin = dex_rl_pbt_fixture(workspace)
            policy_dir = workspace / "003"
            orphan = policy_dir / "restart_checkpoints" / "restart_orphan.pth"
            partial = policy_dir / "restart_checkpoints" / ".partial.tmp"
            write_complete_checkpoint(orphan)
            partial.write_bytes(b"partial")
            (policy_dir / "supervisor.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": 1,
                        "population_id": "test-population",
                        "policy_idx": 3,
                        "request": request,
                    },
                    sort_keys=False,
                )
            )

            supervisor = PbtSupervisor(command)
            with supervisor:
                self.assertTrue(active_pin.is_file())
                self.assertFalse(orphan.exists())
                self.assertFalse(partial.exists())
                supervisor.complete()

            self.assertFalse(active_pin.exists())

    def test_dex_rl_supervisor_rejects_missing_only_active_pin(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, request, active_pin = dex_rl_pbt_fixture(workspace)
            policy_dir = workspace / "003"
            (policy_dir / "supervisor.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": 1,
                        "population_id": "test-population",
                        "policy_idx": 3,
                        "request": request,
                    },
                    sort_keys=False,
                )
            )
            active_pin.unlink()

            supervisor = PbtSupervisor(command)
            with self.assertRaisesRegex(RecipeError, "restart pin does not exist"):
                supervisor.__enter__()

    def test_dex_rl_supervisor_uses_newer_pending_when_active_pin_is_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, active_request, active_pin = dex_rl_pbt_fixture(workspace)
            policy_dir = workspace / "003"
            (policy_dir / "supervisor.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": 1,
                        "population_id": "test-population",
                        "policy_idx": 3,
                        "request": active_request,
                    },
                    sort_keys=False,
                )
            )
            active_pin.unlink()

            pending_pin = policy_dir / "restart_checkpoints" / "restart_newer.pth"
            write_complete_checkpoint(pending_pin)
            pending = yaml.safe_load(yaml.safe_dump(active_request))
            pending["checkpoint"] = str(pending_pin)
            pending["pbt_state"].update(
                {
                    "generation": 5,
                    "population_steps": 3_000_000_000,
                    "training_update": 1500,
                    "exploit_token": "exploit-5",
                }
            )
            (policy_dir / "restart_request.yaml").write_text(
                yaml.safe_dump(pending, sort_keys=False)
            )

            supervisor = PbtSupervisor(command)
            with supervisor:
                self.assertEqual(supervisor.active_request, pending)
                self.assertEqual(supervisor.active_pin, pending_pin.resolve())
                self.assertFalse(supervisor.restart_file.exists())
                supervisor.complete()

    def test_dex_rl_supervisor_rejects_divergent_duplicate_pending_request(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, active_request, _ = dex_rl_pbt_fixture(workspace)
            policy_dir = workspace / "003"
            (policy_dir / "supervisor.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": 1,
                        "population_id": "test-population",
                        "policy_idx": 3,
                        "request": active_request,
                    },
                    sort_keys=False,
                )
            )
            divergent = yaml.safe_load(yaml.safe_dump(active_request))
            divergent["new_params"]["algo_cfg.gamma"] = 0.9
            (policy_dir / "restart_request.yaml").write_text(
                yaml.safe_dump(divergent, sort_keys=False)
            )

            supervisor = PbtSupervisor(command)
            with self.assertRaisesRegex(RecipeError, "divergent payload"):
                supervisor.__enter__()

    def test_dex_rl_supervisor_uses_newer_recovery_when_active_pin_is_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, active_request, active_pin = dex_rl_pbt_fixture(workspace)
            policy_dir = workspace / "003"
            (policy_dir / "supervisor.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": 1,
                        "population_id": "test-population",
                        "policy_idx": 3,
                        "request": active_request,
                    },
                    sort_keys=False,
                )
            )
            active_pin.unlink()

            recovery_checkpoint = policy_dir / "recovery_checkpoints" / "recovery_newer.pth"
            write_complete_checkpoint(recovery_checkpoint)
            (policy_dir / "recovery.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": 1,
                        "policy_idx": 3,
                        "population_id": "test-population",
                        "restart_serial": 1,
                        "generation": 4,
                        "population_steps": 2_600_000_000,
                        "update": 1300,
                        "params": {"algo_cfg.gamma": 0.995},
                        "checkpoint": str(recovery_checkpoint.resolve()),
                        "experiment_name": "dex-rl-policy_3",
                        "parent_policy_idx": 7,
                        "config_fingerprint": "test",
                    },
                    sort_keys=False,
                )
            )

            supervisor = PbtSupervisor(command)
            with supervisor:
                request = supervisor.active_request
                self.assertIsNotNone(request)
                self.assertEqual(request["pbt_state"]["population_steps"], 2_600_000_000)
                self.assertEqual(request["pbt_state"]["training_update"], 1300)
                self.assertTrue(supervisor.active_pin.is_file())
                self.assertNotEqual(supervisor.active_pin, recovery_checkpoint)
                supervisor.complete()

    def test_dex_rl_supervisor_rejects_same_serial_parameter_mismatch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, active_request, _ = dex_rl_pbt_fixture(workspace)
            policy_dir = workspace / "003"
            (policy_dir / "supervisor.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": 1,
                        "population_id": "test-population",
                        "policy_idx": 3,
                        "request": active_request,
                    },
                    sort_keys=False,
                )
            )

            recovery_checkpoint = policy_dir / "recovery_checkpoints" / "recovery_wrong_params.pth"
            write_complete_checkpoint(recovery_checkpoint)
            (policy_dir / "recovery.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": 1,
                        "policy_idx": 3,
                        "population_id": "test-population",
                        "restart_serial": 1,
                        "generation": 4,
                        "population_steps": 2_600_000_000,
                        "update": 1300,
                        "params": {"algo_cfg.gamma": 0.99},
                        "checkpoint": str(recovery_checkpoint.resolve()),
                        "experiment_name": "dex-rl-policy_3",
                        "parent_policy_idx": 7,
                        "config_fingerprint": "test",
                    },
                    sort_keys=False,
                )
            )

            supervisor = PbtSupervisor(command)
            with self.assertRaisesRegex(RecipeError, "same-restart-serial states disagree"):
                supervisor.__enter__()

    def test_dex_rl_supervisor_rejects_incomparable_active_and_recovery_clocks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, active_request, _ = dex_rl_pbt_fixture(workspace)
            policy_dir = workspace / "003"
            (policy_dir / "supervisor.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": 1,
                        "population_id": "test-population",
                        "policy_idx": 3,
                        "request": active_request,
                    },
                    sort_keys=False,
                )
            )

            recovery_checkpoint = policy_dir / "recovery_checkpoints" / "recovery_incomparable.pth"
            write_complete_checkpoint(recovery_checkpoint)
            (policy_dir / "recovery.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": 1,
                        "policy_idx": 3,
                        "population_id": "test-population",
                        "restart_serial": 1,
                        "generation": 3,
                        "population_steps": 2_600_000_000,
                        "update": 1300,
                        "params": {"algo_cfg.gamma": 0.995},
                        "checkpoint": str(recovery_checkpoint.resolve()),
                        "experiment_name": "dex-rl-policy_3",
                        "parent_policy_idx": 7,
                        "config_fingerprint": "test",
                    },
                    sort_keys=False,
                )
            )

            supervisor = PbtSupervisor(command)
            with self.assertRaisesRegex(RecipeError, "clocks are incomparable"):
                supervisor.__enter__()

    def test_dex_rl_supervisor_recovers_latest_shared_self_snapshot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, _, _ = dex_rl_pbt_fixture(workspace)
            policy_dir = workspace / "003"
            checkpoint = policy_dir / "000006.pth"
            write_complete_checkpoint(checkpoint)
            metadata = {
                "policy_idx": 3,
                "population_id": "test-population",
                "generation": 6,
                "resume_generation": 5,
                "restart_serial": 0,
                "population_steps": 3_500,
                "update": 77,
                "objective": 0.4,
                "params": {"algo_cfg.gamma": 0.98},
                "checkpoint": str(checkpoint.resolve()),
                "experiment_name": "dex-rl-policy_3",
                "parent_policy_idx": 2,
                "config_fingerprint": "test",
                "wandb_run_id": "original-policy-run",
            }
            (policy_dir / "000006.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False))

            supervisor = PbtSupervisor(command)
            with supervisor:
                self.assertIsNotNone(supervisor.active_request)
                request = supervisor.active_request
                self.assertEqual(request["pbt_state"]["generation"], 5)
                self.assertEqual(request["pbt_state"]["training_update"], 77)
                self.assertEqual(request["new_params"], {"algo_cfg.gamma": 0.98})
                self.assertEqual(request["wandb_run_id"], "original-policy-run")
                self.assertTrue(supervisor.active_pin.is_file())
                self.assertNotEqual(supervisor.active_pin, checkpoint)
                supervisor.complete()

            self.assertTrue(checkpoint.is_file())
            self.assertFalse((policy_dir / "supervisor.yaml").exists())

    def test_dex_rl_supervisor_prefers_newer_serial_over_higher_generation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, _, _ = dex_rl_pbt_fixture(workspace)
            policy_dir = workspace / "003"

            for generation, restart_serial, steps, update in (
                (10, 2, 1_000, 100),
                (8, 3, 800, 80),
            ):
                checkpoint = policy_dir / f"{generation:06d}.r{restart_serial:06d}.pth"
                write_complete_checkpoint(checkpoint)
                (policy_dir / f"{generation:06d}.yaml").write_text(
                    yaml.safe_dump(
                        {
                            "policy_idx": 3,
                            "population_id": "test-population",
                            "restart_serial": restart_serial,
                            "generation": generation,
                            "resume_generation": generation,
                            "population_steps": steps,
                            "update": update,
                            "objective": 0.4,
                            "params": {"algo_cfg.gamma": 0.99},
                            "checkpoint": str(checkpoint.resolve()),
                            "experiment_name": "dex-rl-policy_3",
                            "parent_policy_idx": 2,
                            "config_fingerprint": "test",
                        },
                        sort_keys=False,
                    )
                )

            supervisor = PbtSupervisor(command)
            with supervisor:
                request = supervisor.active_request
                self.assertIsNotNone(request)
                self.assertEqual(request["pbt_state"]["restart_serial"], 3)
                self.assertEqual(request["pbt_state"]["generation"], 8)
                self.assertEqual(request["pbt_state"]["population_steps"], 800)
                self.assertEqual(request["pbt_state"]["training_update"], 80)
                supervisor.complete()

    def test_dex_rl_supervisor_prefers_newer_periodic_recovery(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            command, _, _ = dex_rl_pbt_fixture(workspace)
            policy_dir = workspace / "003"

            boundary_checkpoint = policy_dir / "000001.pth"
            write_complete_checkpoint(boundary_checkpoint)
            (policy_dir / "000001.yaml").write_text(
                yaml.safe_dump(
                    {
                        "policy_idx": 3,
                        "population_id": "test-population",
                        "generation": 1,
                        "resume_generation": 1,
                        "restart_serial": 0,
                        "population_steps": 100,
                        "update": 10,
                        "objective": 0.4,
                        "params": {"algo_cfg.gamma": 0.99},
                        "checkpoint": str(boundary_checkpoint.resolve()),
                        "experiment_name": "dex-rl-policy_3",
                        "parent_policy_idx": None,
                        "config_fingerprint": "test",
                    },
                    sort_keys=False,
                )
            )

            recovery_checkpoint = policy_dir / "recovery_checkpoints" / "recovery_latest.pth"
            write_complete_checkpoint(recovery_checkpoint)
            (policy_dir / "recovery.yaml").write_text(
                yaml.safe_dump(
                    {
                        "version": 1,
                        "policy_idx": 3,
                        "population_id": "test-population",
                        "generation": 1,
                        "population_steps": 180,
                        "update": 18,
                        "restart_serial": 0,
                        "params": {"algo_cfg.gamma": 0.98},
                        "checkpoint": str(recovery_checkpoint.resolve()),
                        "experiment_name": "dex-rl-policy_3",
                        "parent_policy_idx": 2,
                        "config_fingerprint": "test",
                    },
                    sort_keys=False,
                )
            )

            supervisor = PbtSupervisor(command)
            with supervisor:
                request = supervisor.active_request
                self.assertIsNotNone(request)
                self.assertEqual(request["pbt_state"]["generation"], 1)
                self.assertEqual(request["pbt_state"]["population_steps"], 180)
                self.assertEqual(request["pbt_state"]["training_update"], 18)
                self.assertEqual(request["new_params"], {"algo_cfg.gamma": 0.98})
                self.assertTrue(supervisor.active_pin.is_file())
                supervisor.complete()


class TestRecipeB64(unittest.TestCase):
    def dry_run_tokens(self, argv: list[str]) -> list[str]:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(argv + ["--local", "--num_gpus", "1", "--dry-run"])
        self.assertEqual(code, 0)
        return shlex.split(stdout.getvalue().strip())

    def test_b64_builds_same_command_modulo_recipe_path(self):
        path = recipe_path("kuka_allegro_lift_teacher.yaml")
        encoded = base64.b64encode(path.read_bytes()).decode()
        from_file = self.dry_run_tokens(["--recipe_yaml", str(path)])
        from_b64 = self.dry_run_tokens(["--recipe_b64", encoded, "--recipe_name", path.name])

        def without_provenance(tokens: list[str]) -> list[str]:
            return [t for t in tokens if not t.startswith("--recipe_yaml=")]

        self.assertEqual(without_provenance(from_file), without_provenance(from_b64))
        self.assertTrue(any(t.startswith("--recipe_yaml=") for t in from_b64))

    def test_shipped_recipe_keeps_its_name(self):
        # The provenance upload is what records which experiment ran, so the
        # decoded copy must not land under a bare tempfile name.
        path = recipe_path("kuka_allegro_lift_teacher.yaml")
        encoded = base64.b64encode(path.read_bytes()).decode()
        tokens = self.dry_run_tokens(["--recipe_b64", encoded, "--recipe_name", path.name])
        [provenance] = [t for t in tokens if t.startswith("--recipe_yaml=")]
        self.assertEqual(Path(provenance.split("=", 1)[1]).name, path.name)

    def test_program_recipe_b64_builds_the_same_command_modulo_recipe_path(self):
        # Cluster re-entry decodes the recipe into a temp dir; its command must
        # not depend on that location.
        for name in (
            "kuka_allegro_lift_teacher.yaml",
            "kuka_allegro_lift_distill_stereo.yaml",
        ):
            with self.subTest(recipe=name):
                path = recipe_path(name)
                encoded = base64.b64encode(path.read_bytes()).decode()
                from_file = self.dry_run_tokens(["--recipe_yaml", str(path)])
                from_b64 = self.dry_run_tokens(
                    ["--recipe_b64", encoded, "--recipe_name", path.name]
                )
                self.assertEqual(
                    [t for t in from_file if not t.startswith("--recipe_yaml=")],
                    [t for t in from_b64 if not t.startswith("--recipe_yaml=")],
                )
                self.assertNotIn(
                    "--smoke", launch.build_cluster_command(encoded, path.name, 1, 0, [])
                )

    def test_recipe_b64_and_name_must_be_paired(self):
        encoded = base64.b64encode(b"hydra_args: {}\n").decode()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main(["--recipe_b64", encoded, "--local", "--num_gpus", "1", "--dry-run"])

    def test_recipe_source_flags_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main(
                    [
                        "--recipe_yaml",
                        "x.yaml",
                        "--recipe_b64",
                        "eA==",
                        "--local",
                        "--num_gpus",
                        "1",
                    ]
                )

    def test_one_recipe_source_flag_is_required(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main(["--local", "--num_gpus", "1", "--dry-run"])


class TestHydraOverrideSemantics(unittest.TestCase):
    """Guard the hydra behaviors the passthrough design relies on.

    If an hydra upgrade changes duplicate-override or ``++``-on-existing-key
    semantics, these fail loudly.
    """

    def apply(self, base: dict, overrides: list[str]):
        from hydra._internal.config_loader_impl import ConfigLoaderImpl
        from hydra.core.override_parser.overrides_parser import OverridesParser
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(base)
        parsed = OverridesParser.create().parse_overrides(overrides)
        ConfigLoaderImpl._apply_overrides_to_config(parsed, cfg)
        return cfg

    def test_duplicate_override_last_wins(self):
        cfg = self.apply({"a": 0}, ["a=1", "a=2"])
        self.assertEqual(cfg.a, 2)

    def test_force_add_on_existing_key_overrides(self):
        cfg = self.apply({"a": 0}, ["++a=5"])
        self.assertEqual(cfg.a, 5)

    def test_force_add_on_missing_key_adds(self):
        cfg = self.apply({}, ["++b=1"])
        self.assertEqual(cfg.b, 1)

    def test_unfilled_marker_survives_composition_as_string(self):
        from omegaconf import OmegaConf

        cfg = self.apply({"a": 0}, ["a=???"])
        self.assertEqual(OmegaConf.to_container(cfg, resolve=True), {"a": "???"})

    def test_marker_filled_by_later_override(self):
        cfg = self.apply({"a": 0}, ["a=???", "a=7"])
        self.assertEqual(cfg.a, 7)


ENV_DIR = REPO_ROOT / "src" / "dextrah" / "envs"


def _recipe_folder_problems(path: Path, recipe_dir: Path) -> list[str]:
    """How a recipe departs from ``<recipe_dir>/<task>/``, where ``<task>`` is the folder after
    ``<robot>`` in every stage's agent yaml path (``src/dextrah/envs/<robot>/<task>/...``)."""
    recipe = load_recipe(str(path))
    # Resolved, so a `..` in config_path is judged by the agent yaml it loads.
    agent_yamls = [launch.program_agent_yaml(recipe, stage).resolve() for stage in recipe.stages]
    outside = [str(agent) for agent in agent_yamls if not agent.is_relative_to(ENV_DIR)]
    if outside:
        return [f"agent yaml outside {ENV_DIR.relative_to(REPO_ROOT)}: {outside}"]
    tasks = sorted({agent.relative_to(ENV_DIR).parts[1] for agent in agent_yamls})
    if len(tasks) != 1:
        return [f"stages name agent yamls in env-task folders {tasks}"]
    folder = path.parent.relative_to(recipe_dir)
    if folder != Path(tasks[0]):
        return [f"lives in {str(folder)!r}; its agent yaml's env-task folder is {tasks[0]!r}"]
    return []


class TestCommittedRecipes(unittest.TestCase):
    def test_program_task_recipes_live_in_their_env_task_folder(self):
        from dextrah.envs import register_task

        recipes = sorted(RECIPE_DIR.rglob("*.yaml"))
        self.assertTrue(recipes)
        self.assertEqual(len({path.stem for path in recipes}), len(recipes))
        for path in recipes:
            for stage in load_recipe(str(path)).stages:
                task = stage.cli_args["task"]
                assert isinstance(task, str)
                register_task(task)
            with self.subTest(recipe=str(path.relative_to(RECIPE_DIR))):
                self.assertEqual(_recipe_folder_problems(path, RECIPE_DIR), [])

    def test_recipe_folder_check_refuses_a_misplaced_recipe(self):
        lift_agent = "src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_ppo_cfg.yaml"
        reposing_agent = (
            "src/dextrah/envs/kuka_allegro/lift/../cspace_reposing/agents/"
            "dex_rl_cspace_reposing_ppo_cfg.yaml"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for folder in ("lift", "insertion", ".", "lift/kuka_allegro"):
                (root / folder).mkdir(exist_ok=True)
                (root / folder / "teacher.yaml").write_text(
                    VALID_RECIPE + f"config_path: {lift_agent}\n"
                )
            (root / "lift" / "reposing.yaml").write_text(
                VALID_RECIPE + f"config_path: {reposing_agent}\n"
            )
            self.assertEqual(_recipe_folder_problems(root / "lift" / "teacher.yaml", root), [])
            self.assertEqual(
                _recipe_folder_problems(root / "insertion" / "teacher.yaml", root),
                ["lives in 'insertion'; its agent yaml's env-task folder is 'lift'"],
            )
            self.assertEqual(
                _recipe_folder_problems(root / "teacher.yaml", root),
                ["lives in '.'; its agent yaml's env-task folder is 'lift'"],
            )
            self.assertEqual(
                _recipe_folder_problems(root / "lift" / "kuka_allegro" / "teacher.yaml", root),
                ["lives in 'lift/kuka_allegro'; its agent yaml's env-task folder is 'lift'"],
            )
            self.assertEqual(
                _recipe_folder_problems(root / "lift" / "reposing.yaml", root),
                ["lives in 'lift'; its agent yaml's env-task folder is 'cspace_reposing'"],
            )

    def test_recipe_lookup_rejects_missing_and_duplicate_names(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with patch("tests.recipe_paths.RECIPE_DIR", root):
                with self.assertRaisesRegex(ValueError, "expected one recipe"):
                    recipe_path("teacher")
                method = root / "method"
                method.mkdir()
                nested = method / "teacher.yaml"
                nested.write_text(VALID_RECIPE)
                self.assertEqual(recipe_path("teacher"), nested)
                self.assertEqual(recipe_path("teacher.yaml"), nested)
                (root / "teacher.yaml").write_text(VALID_RECIPE)
                with self.assertRaisesRegex(ValueError, "expected one recipe"):
                    recipe_path("teacher")

    def test_program_recipes_declare_their_agent_yaml(self):
        # --smoke reads a program recipe's minibatch keys off the agent yaml
        # named by config_path and never from the task's registered
        # dex_rl_entry_point_cfg (dex-rl alone falls back to it), so every
        # program stage — inherited root fields included — names an existing
        # file here, where a recipe that leaves it to the registry fails at
        # review rather than at its author's first smoke.
        program_stages = 0
        for path in sorted(RECIPE_DIR.rglob("*.yaml")):
            recipe = load_recipe(str(path))
            for stage in recipe.stages:
                with self.subTest(recipe=str(path.relative_to(RECIPE_DIR)), stage=stage.name):
                    agent_yaml = launch.program_agent_yaml(recipe, stage)
                    self.assertTrue(agent_yaml.is_file(), agent_yaml)
                program_stages += 1
        self.assertTrue(program_stages)

    def test_every_recipe_parses_and_builds(self):
        # A flat recipe is one stage; a stages: chain builds one command per stage.
        recipes = sorted(RECIPE_DIR.rglob("*.yaml"))
        self.assertTrue(recipes)
        for path in recipes:
            recipe = load_recipe(str(path))
            for stage in recipe.stages:
                with self.subTest(recipe=str(path.relative_to(RECIPE_DIR)), stage=stage.name):
                    cmd = build_command(recipe, num_gpus=1, passthrough=[], stage=stage)
                    self.assertIn(f"--recipe_yaml={path}", cmd)

    def test_wandb_project_is_required_at_launch(self):
        # Every launch chooses its W&B project: every recipe carries it as a
        # ??? flag.
        recipes = sorted(RECIPE_DIR.rglob("*.yaml"))
        self.assertTrue(recipes)
        for path in recipes:
            recipe = load_recipe(str(path))
            for stage in recipe.stages:
                with self.subTest(recipe=path.name, stage=stage.name):
                    self.assertEqual(stage.cli_args["wandb_project"], "???")

    def test_program_vision_recipes_keep_physics_defaults_and_require_a_teacher(self):
        for name in (
            "kuka_allegro_lift_distill_stereo.yaml",
            "rizon_sharpa_lift_distill_stereo.yaml",
        ):
            with self.subTest(recipe=name):
                recipe = load_recipe(recipe_path(name))
                self.assertNotIn("env.objects.spawn_per_env", recipe.hydra_args)
                self.assertNotIn("physics", recipe.hydra_args)
                self.assertEqual(recipe.cli_args["teacher_ckpt"], "???")

    def test_program_vision_teacher_checkpoint_overrides_win(self) -> None:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--teacher_ckpt")
        for recipe_name, overrides, teacher_ckpt in (
            (
                "rizon_sharpa_lift_distill_stereo.yaml",
                ["--teacher_ckpt", "/tmp/task_teacher.pth"],
                "/tmp/task_teacher.pth",
            ),
            (
                "kuka_allegro_lift_distill_stereo.yaml",
                [
                    "--teacher_ckpt=wandb:<entity>/PROJECT/OLD_TEACHER_RUN",
                    "--teacher_ckpt=wandb:<entity>/PROJECT/TASK_TEACHER_RUN",
                ],
                "wandb:<entity>/PROJECT/TASK_TEACHER_RUN",
            ),
        ):
            with self.subTest(recipe=recipe_name):
                recipe = load_recipe(recipe_path(recipe_name))
                command = build_command(recipe, num_gpus=1, passthrough=overrides)
                args, _ = parser.parse_known_args(command)
                self.assertEqual(args.teacher_ckpt, teacher_ckpt)

    def test_rizon_sharpa_gym_spec_exposes_dex_rl_configs(self):
        import gymnasium as gym

        from dextrah.envs import register_task

        register_task("Dextrah-RizonSharpa-Lift-Program")
        kwargs = gym.spec("Dextrah-RizonSharpa-Lift-Program").kwargs
        self.assertEqual(
            kwargs["dex_rl_entry_point_cfg"],
            "dextrah.envs.rizon_sharpa.lift.agents:dex_rl_ppo_cfg.yaml",
        )
        register_task("Dextrah-RizonSharpa-Lift-Distill-Program")
        student_kwargs = gym.spec("Dextrah-RizonSharpa-Lift-Distill-Program").kwargs
        self.assertEqual(
            student_kwargs["dex_rl_dagger_entry_point_cfg"],
            "dextrah.envs.rizon_sharpa.lift.agents:dex_rl_dagger_cfg.yaml",
        )

    def test_rizon_sharpa_dex_rl_agent_configs_use_rizon_observation_key(self):
        from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

        teacher = load_recipe("configs/train/lift/rizon_sharpa_lift_teacher.yaml")
        self.assertEqual(
            teacher.cli_args["config_path"],
            "src/dextrah/envs/rizon_sharpa/lift/agents/dex_rl_ppo_cfg.yaml",
        )
        teacher_cfg = load_dex_rl_cfg(
            config_path=str(REPO_ROOT / teacher.cli_args["config_path"]),
            algorithm="ppo",
            extra_args=render_hydra_args(teacher.hydra_args),
        )
        self.assertEqual(
            list(teacher_cfg["policy"]["obs_specs"]),
            teacher_cfg["obs_groups"]["obs"],
        )
        self.assertIn("hand2object", teacher_cfg["obs_groups"]["obs"])
        self.assertNotIn("5pt_hand2object", teacher_cfg["obs_groups"]["obs"])
        self.assertIn("hand2object", teacher_cfg["obs_groups"]["states"])

        student = load_recipe("configs/train/lift/rizon_sharpa_lift_distill_stereo.yaml")
        self.assertEqual(
            student.cli_args["config_path"],
            "src/dextrah/envs/rizon_sharpa/lift/agents/dex_rl_dagger_cfg.yaml",
        )
        student_cfg = load_dex_rl_cfg(
            config_path=str(REPO_ROOT / student.cli_args["config_path"]),
            algorithm="dagger",
            extra_args=render_hydra_args(student.hydra_args),
        )
        self.assertIn("6pt_hand2object", student_cfg["obs_groups"]["states"])
        self.assertIn("hand2object", student_cfg["obs_groups"]["teacher"])
        self.assertNotIn("6pt_hand2object", student_cfg["obs_groups"]["obs"])
        self.assertNotIn("5pt_hand2object", student_cfg["obs_groups"]["states"])
        self.assertNotIn("5pt_hand2object", student_cfg["obs_groups"]["teacher"])

    def test_rizon_sharpa_dex_rl_ppo_keeps_rs_training_overrides(self):
        from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

        recipe = load_recipe("configs/train/lift/rizon_sharpa_lift_teacher.yaml")
        dex_rl_cfg = load_dex_rl_cfg(
            config_path=str(REPO_ROOT / recipe.cli_args["config_path"]),
            algorithm="ppo",
            extra_args=render_hydra_args(recipe.hydra_args),
        )
        # No horizon in the block: dex-rl takes it from algo_cfg.num_updates,
        # so a bounded run anneals over its own budget.
        self.assertEqual(
            dex_rl_cfg["algo_cfg"]["lr_scheduler"],
            {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler", "lr_min": 1.0e-6},
        )
        self.assertNotIn("lr_scheduler", dex_rl_cfg["critic"])

    def test_vision_recipes_need_no_enable_cameras_flag(self):
        for name in (
            "kuka_allegro_lift_distill_stereo.yaml",
            "rizon_sharpa_lift_distill_stereo.yaml",
        ):
            with self.subTest(recipe=name):
                recipe = load_recipe(recipe_path(name))
                command = build_command(recipe, num_gpus=1, passthrough=[])

                self.assertNotIn("--enable_cameras", command)


if __name__ == "__main__":
    unittest.main()


class TestAllocatorOptIn(unittest.TestCase):
    """PYTORCH_CUDA_ALLOC_CONF is opt-in only: the launcher sets NO
    allocator default, because a silent allocator default is a global
    behavior change; expandable_segments has broken both dex_rl
    cross-process IPC under OSMO seccomp and, operationally, distillation
    runs. A caller-set value passes through untouched."""

    def _subprocess_env(self):
        with patch.object(
            launch.subprocess,
            "run",
            side_effect=training_outcomes([0]),
        ) as run:
            run_training(["train"], retries=0)
        return run.call_args.kwargs["env"]

    def test_no_default_is_set(self):
        with patch.dict(launch.os.environ, {}, clear=False):
            launch.os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            env = self._subprocess_env()
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", env)

    def test_caller_env_passes_through(self):
        with patch.dict(launch.os.environ, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}):
            env = self._subprocess_env()
        self.assertEqual(env["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
