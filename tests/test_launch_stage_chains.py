"""Tests for ``stages:`` chain recipes in the training recipe launcher."""

import contextlib
import io
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from dextrah.training import launch
from dextrah.training.launch import (
    RecipeError,
    build_cluster_command,
    build_command,
    latest_checkpoint,
    load_recipe,
    main,
    run_training,
    smoke_overrides,
    validate_stage_passthrough,
)

CHAIN = """\
task: ChainTask
num_envs: 4096
seed: -1
wandb_project: ???
hydra_args:
  env.full_scene_randomization_from_start: true
stages:
  bc:
    algorithm: dagger
    config_path: cfgs/bc.yaml
    teacher_ckpt: ???
    experiment_name: chain_bc
    hydra_args:
      env.starting_adr_increments: 20
  ppo:
    handoff: init_policy_ckpt
    algorithm: ppo
    config_path: cfgs/ppo.yaml
    experiment_name: chain_ppo
    hydra_args:
      env.starting_adr_increments: 50
      algo_cfg.batch_size: 16384
      algo_cfg.policy_update_after: 20
"""


def write_recipe(tmpdir: str, text: str, name: str = "chain.yaml") -> str:
    path = Path(tmpdir) / name
    path.write_text(text)
    return str(path)


def edited(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


def write_agent_yamls(root: Path) -> None:
    directory = root / "cfgs"
    directory.mkdir()
    (directory / "bc.yaml").write_text("algo_cfg:\n  batch_size: 128\n")
    (directory / "ppo.yaml").write_text("algo_cfg:\n  batch_size: 128\n  policy_update_after: 20\n")


def write_complete_checkpoint(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weight": 1}, path)


class TestChainRecipeLoading(unittest.TestCase):
    def test_stages_inherit_the_job_body_and_override_with_new_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            recipe = load_recipe(write_recipe(tmp, CHAIN))
        self.assertTrue(recipe.is_chain)
        self.assertEqual([stage.name for stage in recipe.stages], ["bc", "ppo"])
        bc, ppo = recipe.stages
        for stage in (bc, ppo):
            self.assertEqual(stage.cli_args["task"], "ChainTask")
            self.assertEqual(stage.cli_args["num_envs"], 4096)
            self.assertEqual(stage.cli_args["wandb_project"], "???")
            self.assertIs(stage.hydra_args["env.full_scene_randomization_from_start"], True)
        self.assertEqual(bc.cli_args["algorithm"], "dagger")
        self.assertEqual(bc.hydra_args["env.starting_adr_increments"], 20)
        self.assertIsNone(bc.handoff)
        self.assertEqual(ppo.hydra_args["env.starting_adr_increments"], 50)
        self.assertEqual(ppo.handoff, "init_policy_ckpt")
        self.assertNotIn("teacher_ckpt", ppo.cli_args)

    def test_document_order_is_execution_order(self):
        swapped = CHAIN.replace("  bc:\n", "  zz_bc:\n")
        # Rename so the mapping order (not sorting) decides: 'zz_bc' still first.
        with tempfile.TemporaryDirectory() as tmp:
            recipe = load_recipe(write_recipe(tmp, swapped))
        self.assertEqual([stage.name for stage in recipe.stages], ["zz_bc", "ppo"])

    def test_restating_an_inherited_value_raises(self):
        text = edited(CHAIN, "    algorithm: ppo\n", "    algorithm: ppo\n    num_envs: 4096\n")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "restates the job-level value"):
                load_recipe(write_recipe(tmp, text))
        text = edited(
            CHAIN,
            "      env.starting_adr_increments: 50\n",
            "      env.starting_adr_increments: 50\n"
            "      env.full_scene_randomization_from_start: true\n",
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "restates the job-level value"):
                load_recipe(write_recipe(tmp, text))

    def test_handoff_at_job_level_raises(self):
        text = edited(CHAIN, "seed: -1\n", "seed: -1\nhandoff: init_policy_ckpt\n")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "handoff is a stage key"):
                load_recipe(write_recipe(tmp, text))

    def test_job_level_keys_inside_a_stage_raise(self):
        line = "mounts: [swift://h/b/:dex/x]"
        text = edited(CHAIN, "    algorithm: ppo\n", f"    algorithm: ppo\n    {line}\n")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "mounts is job-level"):
                load_recipe(write_recipe(tmp, text))

    def test_first_stage_with_handoff_raises(self):
        text = edited(
            CHAIN,
            "    algorithm: dagger\n",
            "    algorithm: dagger\n    handoff: init_policy_ckpt\n",
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "first stage has no previous stage"):
                load_recipe(write_recipe(tmp, text))

    def test_handoff_spelled_as_a_flag_raises(self):
        text = edited(CHAIN, "    handoff: init_policy_ckpt\n", "    handoff: --init_policy_ckpt\n")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "bare name"):
                load_recipe(write_recipe(tmp, text))

    def test_job_level_experiment_name_does_not_satisfy_a_stage(self):
        text = edited(CHAIN, "    experiment_name: chain_ppo\n", "")
        text = edited(text, "task: ChainTask\n", "task: ChainTask\nexperiment_name: shared\n")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "experiment_name is required"):
                load_recipe(write_recipe(tmp, text))

    def test_later_stage_without_handoff_raises(self):
        text = edited(CHAIN, "    handoff: init_policy_ckpt\n", "")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "needs handoff"):
                load_recipe(write_recipe(tmp, text))

    def test_handoff_flag_also_set_in_the_body_raises(self):
        text = edited(
            CHAIN, "    algorithm: ppo\n", "    algorithm: ppo\n    init_policy_ckpt: some.pth\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "launcher fills it"):
                load_recipe(write_recipe(tmp, text))

    def test_a_resume_key_in_a_stage_or_the_job_body_raises(self):
        # Like a trailing --resume: it would override the hand-off, and every launch of the
        # chain would resume.
        for old, new in (
            ("    algorithm: ppo\n", "    algorithm: ppo\n    resume: x.pth\n"),
            ("    algorithm: dagger\n", "    algorithm: dagger\n    resume: x.pth\n"),
            ("num_envs: 4096\n", "num_envs: 4096\nresume: x.pth\n"),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(RecipeError, "resume one stage with --stage"):
                    load_recipe(write_recipe(tmp, edited(CHAIN, old, new)))

    def test_single_stage_chain_raises(self):
        text = CHAIN.split("  ppo:\n")[0]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "two or more"):
                load_recipe(write_recipe(tmp, text))

    def test_dex_rl_stage_without_experiment_name_raises(self):
        text = edited(CHAIN, "    experiment_name: chain_ppo\n", "")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "experiment_name is required"):
                load_recipe(write_recipe(tmp, text))

    def test_recipe_setting_log_dir_root_raises(self):
        text = edited(
            CHAIN, "    algorithm: ppo\n", "    algorithm: ppo\n    log_dir_root: logs/x\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RecipeError, "launcher-owned"):
                load_recipe(write_recipe(tmp, text))

    def test_a_chain_has_no_single_command_and_unknown_stages_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            recipe = load_recipe(write_recipe(tmp, CHAIN))
        with self.assertRaisesRegex(RecipeError, "address a stage"):
            recipe.cli_args
        with self.assertRaisesRegex(RecipeError, "no stage 'distill'"):
            recipe.stage("distill")


class TestChainCommands(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.recipe = load_recipe(write_recipe(self.tmp.name, CHAIN))

    def tearDown(self):
        self.tmp.cleanup()

    def test_each_stage_gets_its_own_train_dir(self):
        with patch.dict(launch.os.environ, {}, clear=True):
            for stage in self.recipe.stages:
                cmd = build_command(self.recipe, num_gpus=1, passthrough=[], stage=stage)
                self.assertIn(f"--log_dir_root=logs/dex_rl/chain/{stage.name}", cmd)
                self.assertFalse(
                    any(token.startswith(("--wandb_run_id", "--wandb_group")) for token in cmd)
                )

    def test_osmo_identity_is_per_stage_and_precedes_the_passthrough(self):
        passthrough = ["--wandb_run_id=mine", "--wandb_group=mine"]
        with patch.dict(launch.os.environ, {"OSMO_WORKFLOW_ID": "wf-7"}, clear=True):
            for stage in self.recipe.stages:
                cmd = build_command(self.recipe, num_gpus=1, passthrough=passthrough, stage=stage)
                self.assertIn(f"--wandb_run_id=wf-7-{stage.name}", cmd)
                self.assertIn("--wandb_group=wf-7", cmd)
                self.assertLess(
                    cmd.index(f"--wandb_run_id=wf-7-{stage.name}"), cmd.index("--wandb_run_id=mine")
                )
                self.assertLess(cmd.index("--wandb_group=wf-7"), cmd.index("--wandb_group=mine"))

    def test_handoff_value_fills_the_stage_flag(self):
        cmd = build_command(
            self.recipe,
            num_gpus=1,
            passthrough=[],
            stage=self.recipe.stages[1],
            handoff_value="/logs/bc/nn/last_x.pth",
        )
        self.assertIn("--init_policy_ckpt=/logs/bc/nn/last_x.pth", cmd)

    def test_smoke_zeroes_the_warm_up_only_where_the_recipe_declares_it(self):
        bc, ppo = self.recipe.stages
        root = Path(self.tmp.name)
        write_agent_yamls(root)
        with patch.object(launch, "REPO_ROOT", root):
            self.assertNotIn("algo_cfg.policy_update_after=0", smoke_overrides(self.recipe, bc))
            ppo_overrides = smoke_overrides(self.recipe, ppo)
        self.assertIn("algo_cfg.policy_update_after=0", ppo_overrides)
        self.assertIn("algo_cfg.batch_size=48", ppo_overrides)
        self.assertIn("algo_cfg.num_updates=2", ppo_overrides)
        self.assertIn("--no-wandb", ppo_overrides)

    def test_cluster_command_carries_the_stage(self):
        cmd = build_cluster_command("b64", "chain.yaml", 4, 3, ["--x"], stage="ppo")
        self.assertEqual(cmd[cmd.index("--stage") + 1], "ppo")
        self.assertNotIn("--stage", build_cluster_command("b64", "chain.yaml", 4, 3, []))


class TestStagePassthrough(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.recipe = load_recipe(write_recipe(self.tmp.name, CHAIN))

    def tearDown(self):
        self.tmp.cleanup()

    def test_chain_mode_rejects_the_handoff_flag_in_either_spelling(self):
        for passthrough in (["--init_policy_ckpt=x.pth"], ["--init_policy_ckpt", "x.pth"]):
            with self.assertRaisesRegex(RecipeError, "filled by the launcher"):
                validate_stage_passthrough(self.recipe, passthrough, None)
        validate_stage_passthrough(self.recipe, ["--wandb_project=p"], None)

    def test_chain_mode_rejects_the_resume_flag(self):
        # --resume reaches every stage and dex-rl prefers it over --init_policy_ckpt.
        for passthrough in (["--resume=x.pth"], ["--resume", "x.pth"]):
            with self.assertRaisesRegex(RecipeError, "resume one stage with --stage"):
                validate_stage_passthrough(self.recipe, passthrough, None)

    def test_log_dir_root_is_rejected_in_both_modes(self):
        for stage_name in (None, "ppo"):
            with self.assertRaisesRegex(RecipeError, "launcher-owned"):
                validate_stage_passthrough(
                    self.recipe, ["--log_dir_root=x", "--init_policy_ckpt=y"], stage_name
                )

    def test_the_matcher_follows_the_recipe_handoff_flag(self):
        text = edited(CHAIN, "    handoff: init_policy_ckpt\n", "    handoff: teacher_ckpt\n")
        text = edited(text, "    teacher_ckpt: ???\n", "")
        recipe = load_recipe(write_recipe(self.tmp.name, text, name="distill_chain.yaml"))
        with self.assertRaisesRegex(RecipeError, "--teacher_ckpt is filled by the launcher"):
            validate_stage_passthrough(recipe, ["--teacher_ckpt=t.pth"], None)
        validate_stage_passthrough(
            recipe, ["--init_policy_ckpt=x.pth"], None
        )  # not this chain's handoff
        with self.assertRaisesRegex(RecipeError, "pass one of"):
            validate_stage_passthrough(recipe, ["--init_policy_ckpt=x.pth"], "ppo")

    def test_single_stage_requires_its_input(self):
        with self.assertRaisesRegex(RecipeError, "pass one of"):
            validate_stage_passthrough(self.recipe, ["--wandb_project=p"], "ppo")
        validate_stage_passthrough(self.recipe, ["--init_policy_ckpt=x.pth"], "ppo")
        validate_stage_passthrough(self.recipe, ["--resume=wandb:e/p/run-ppo"], "ppo")
        validate_stage_passthrough(self.recipe, [], "bc")  # no handoff on the first stage

    def test_stage_flag_needs_a_chain_and_a_known_stage(self):
        flat = load_recipe(
            write_recipe(self.tmp.name, "task: T\nhydra_args: {}\n", name="flat.yaml")
        )
        with self.assertRaisesRegex(RecipeError, "--stage applies to stages"):
            validate_stage_passthrough(flat, [], "bc")
        with self.assertRaisesRegex(RecipeError, "no stage 'distill'"):
            validate_stage_passthrough(self.recipe, [], "distill")


class TestChainRun(unittest.TestCase):
    """run_local over a chain with subprocess.run replaced by a fake trainer."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.recipe_path = write_recipe(self.tmp.name, CHAIN)
        self.commands: list[list[str]] = []
        write_agent_yamls(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def _fake_trainer(
        self, *, complete=True, markers=1, stale=False, returncode=0, missing=False, truncated=False
    ):
        def run(cmd, *, env, **_):
            self.commands.append(list(cmd))
            if returncode == 0:
                # The entrypoint's main returned: its rank's completion sentinel.
                Path(f"{env[launch.COMPLETED_FILE_ENV]}.0").touch()
            log_root = next(t.split("=", 1)[1] for t in cmd if t.startswith("--log_dir_root="))
            experiment = next(t.split("=", 1)[1] for t in cmd if t.startswith("--experiment_name="))
            for i in range(markers):
                run_dir = self.root / log_root / f"{experiment}_run{i}" / "nn"
                # The marker names the OLDER save: a periodic save at the terminal
                # update is the terminal checkpoint even when a newer file exists.
                checkpoint = run_dir / f"last_{experiment}_ep_1_rew_0.0000.pth"
                newer = run_dir / f"last_{experiment}_ep_2_rew_0.0000.pth"
                write_complete_checkpoint(checkpoint)
                write_complete_checkpoint(newer)
                if truncated:
                    checkpoint.write_bytes(b"PK\x03\x04unfinished")
                if missing:
                    checkpoint.unlink()
                if complete:
                    marker = run_dir / launch._FINAL_CHECKPOINT_MARKER
                    marker.write_text(checkpoint.name + "\n")
                    stamp = time.time() - 3600 if stale else time.time() + 2
                    os.utime(marker, (stamp, stamp))
            return Mock(returncode=returncode)

        return run

    def _run(self, fake, extra=()):
        argv = ["--local", "--num_gpus", "1", "--recipe_yaml", self.recipe_path, *extra]
        with (
            patch.object(launch, "REPO_ROOT", self.root),
            patch.object(launch.subprocess, "run", side_effect=fake),
            patch.dict(launch.os.environ, {}, clear=True),
        ):
            return main(argv)

    def test_stages_run_in_order_and_hand_off_the_terminal_checkpoint(self):
        self.assertEqual(self._run(self._fake_trainer()), 0)
        self.assertEqual(len(self.commands), 2)
        bc_cmd, ppo_cmd = self.commands
        self.assertIn("--log_dir_root=logs/dex_rl/chain/bc", bc_cmd)
        self.assertIn("--log_dir_root=logs/dex_rl/chain/ppo", ppo_cmd)
        handoff = next(t for t in ppo_cmd if t.startswith("--init_policy_ckpt="))
        path = Path(handoff.split("=", 1)[1])
        self.assertTrue(path.is_file())
        self.assertEqual(path.parent.parent.parent, self.root / "logs/dex_rl/chain/bc")
        self.assertEqual(
            path.name, "last_chain_bc_ep_1_rew_0.0000.pth"
        )  # the marker, not the newest

    def test_a_marker_naming_a_missing_checkpoint_aborts(self):
        with self.assertRaisesRegex(RuntimeError, "is missing"):
            self._run(self._fake_trainer(missing=True))

    def test_a_marker_naming_an_incomplete_checkpoint_aborts(self):
        with self.assertRaisesRegex(RuntimeError, "not a complete archive"):
            self._run(self._fake_trainer(truncated=True))

    def test_stage_that_exits_zero_without_a_marker_aborts_the_chain(self):
        with self.assertRaisesRegex(RuntimeError, "0 terminal-checkpoint markers"):
            self._run(self._fake_trainer(complete=False))
        self.assertEqual(len(self.commands), 1)

    def test_two_markers_abort_the_chain(self):
        with self.assertRaisesRegex(RuntimeError, "2 terminal-checkpoint markers"):
            self._run(self._fake_trainer(markers=2))

    def test_a_marker_older_than_the_stage_start_is_ignored(self):
        with self.assertRaisesRegex(RuntimeError, "0 terminal-checkpoint markers"):
            self._run(self._fake_trainer(stale=True))

    def test_non_zero_stage_aborts_without_starting_the_next(self):
        self.assertEqual(self._run(self._fake_trainer(returncode=3)), 3)
        self.assertEqual(len(self.commands), 1)

    def test_dry_run_prints_every_stage_with_a_placeholder_hand_off(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(self._run(self._fake_trainer(), extra=["--dry-run"]), 0)
        self.assertEqual(self.commands, [])
        self.assertIn(
            "[launch] hand-off: --init_policy_ckpt=<terminal checkpoint of stage bc>",
            stdout.getvalue(),
        )

    def test_single_stage_with_supplied_input_builds_one_command(self):
        self.assertEqual(
            self._run(
                self._fake_trainer(), extra=["--stage", "ppo", "--", "--init_policy_ckpt=x.pth"]
            ),
            0,
        )
        self.assertEqual(len(self.commands), 1)
        self.assertIn("--init_policy_ckpt=x.pth", self.commands[0])
        self.assertIn("--log_dir_root=logs/dex_rl/chain/ppo", self.commands[0])

    def test_smoke_shrinks_every_stage_and_still_hands_off(self):
        self.assertEqual(self._run(self._fake_trainer(), extra=["--smoke"]), 0)
        bc_cmd, ppo_cmd = self.commands
        for cmd in (bc_cmd, ppo_cmd):
            self.assertIn("algo_cfg.num_updates=2", cmd)
            self.assertIn("--num_envs=48", cmd)
            self.assertIn("--no-wandb", cmd)
        self.assertNotIn("algo_cfg.policy_update_after=0", bc_cmd)
        self.assertIn("algo_cfg.policy_update_after=0", ppo_cmd)
        self.assertIn("algo_cfg.batch_size=48", ppo_cmd)
        self.assertTrue(any(t.startswith("--init_policy_ckpt=") for t in ppo_cmd))

    def test_smoke_of_a_single_stage_builds_one_shrunk_command(self):
        self.assertEqual(
            self._run(
                self._fake_trainer(),
                extra=["--smoke", "--stage", "ppo", "--", "--init_policy_ckpt=x.pth"],
            ),
            0,
        )
        (cmd,) = self.commands
        self.assertIn("algo_cfg.num_updates=2", cmd)
        self.assertIn("algo_cfg.policy_update_after=0", cmd)
        self.assertIn("--init_policy_ckpt=x.pth", cmd)

    def test_chain_mode_rejects_a_handoff_flag_in_the_passthrough(self):
        with self.assertRaisesRegex(RecipeError, "filled by the launcher"):
            self._run(self._fake_trainer(), extra=["--", "--init_policy_ckpt=x.pth"])
        self.assertEqual(self.commands, [])


class TestScopedRetryLookup(unittest.TestCase):
    def test_latest_checkpoint_root_ignores_newer_saves_outside_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inside = root / "logs/dex_rl/chain/ppo/run/nn/last_a.pth"
            outside = root / "logs/dex_rl/chain/bc/run/nn/last_b.pth"
            write_complete_checkpoint(inside)
            write_complete_checkpoint(outside)
            os.utime(inside, (1000, 1000))
            os.utime(outside, (2000, 2000))
            with patch.object(launch, "REPO_ROOT", root):
                self.assertEqual(
                    latest_checkpoint(since=0, root=root / "logs/dex_rl/chain/ppo"), str(inside)
                )
                self.assertEqual(latest_checkpoint(since=0), str(outside))

    def test_run_training_forwards_the_checkpoint_root_to_the_retry_lookup(self):
        outcomes = [Mock(returncode=1), Mock(returncode=0)]
        with (
            patch.object(launch.time, "sleep"),
            patch.object(launch, "latest_checkpoint", return_value=None) as lookup,
            patch.object(launch.subprocess, "run", side_effect=outcomes),
        ):
            run_training(["train"], retries=1, checkpoint_root=Path("/logs/dex_rl/chain/ppo"))
        self.assertEqual(lookup.call_args.kwargs["root"], Path("/logs/dex_rl/chain/ppo"))


class TestChainSubmit(unittest.TestCase):
    """The submit path validates the passthrough before any job is composed."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.recipe_path = write_recipe(self.tmp.name, CHAIN)
        self.base = [
            "--profile",
            "configs/osmo/dex.toml",
            "--workflow_name",
            "w",
            "--num_gpus",
            "4",
            "--dry-run",
            "--recipe_yaml",
            self.recipe_path,
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def test_handoff_flag_in_the_passthrough_fails_before_submission(self):
        with patch.object(launch, "submit_to_osmo") as submit:
            with self.assertRaisesRegex(RecipeError, "filled by the launcher"):
                main(self.base + ["--", "--init_policy_ckpt=x.pth"])
        submit.assert_not_called()

    def test_stage_is_forwarded_into_the_cluster_command(self):
        with patch.object(launch, "submit_to_osmo", return_value=0) as submit:
            self.assertEqual(
                main(self.base + ["--stage", "ppo", "--", "--init_policy_ckpt=x.pth"]), 0
            )
        [job] = submit.call_args.args[0].jobs
        self.assertIn("--stage ppo", job.command)
