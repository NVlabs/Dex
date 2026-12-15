"""Tests for the submission mode of the training CLI (dextrah.training.launch)."""

import contextlib
import io
import unittest
from argparse import Namespace
from dataclasses import replace
from unittest.mock import patch

from dextrah.osmo.submit import Submission, check_registered
from dextrah.training.launch import (
    DEFAULT_CLUSTER_RETRIES,
    REPO_ROOT,
    RecipeError,
    SubmitError,
    build_cluster_command,
    build_jobs,
    load_recipe,
    main,
    pbt_num_policies,
    submission_mounts,
)

RECIPE_B64 = "UkVDSVBF"
RECIPE_NAME = "dextrah_kuka_allegro.yaml"
RECIPE_MOUNT = "swift://bucket/assets/:dex/src/dextrah/assets/test_inputs"
PROFILE = ["--profile", "configs/osmo/dex.toml"]


def make_args(**kwargs) -> Namespace:
    fields = {
        "workflow_name": "ka_teacher",
        "num_gpus": 8,
        "pool": None,
        "cpu": None,
        "memory": None,
        "storage": None,
        "exec_timeout": None,
        "mount": None,
        "seeds": None,
        "retries": 0,
        "allow_dirty": False,
        "pbt": False,
        "pbt_root": None,
        "pbt_policy_idx": None,
        "dep_commit": None,
        "stage": None,
        "passthrough": [],
        "profile": "configs/osmo/dex.toml",
        "priority": None,
    }
    fields.update(kwargs)
    return Namespace(**fields)


def submitted(argv: list[str]) -> tuple[Submission, bool]:
    """The Submission main() hands to dextrah.osmo, which is not called for real."""
    captured = []

    def fake_submit(submission: Submission, *, dry_run: bool) -> int:
        captured.append((submission, dry_run))
        return 0

    with patch("dextrah.training.launch.submit_to_osmo", fake_submit):
        assert main(argv) == 0
    [(submission, dry_run)] = captured
    return submission, dry_run


class TestBuildClusterCommand(unittest.TestCase):
    def test_container_python_and_gpu_count(self):
        cmd = build_cluster_command(RECIPE_B64, RECIPE_NAME, 8, 0, [])
        self.assertEqual(
            cmd,
            [
                "python",
                "-m",
                "dextrah.training.launch",
                "--local",
                f"--recipe_b64={RECIPE_B64}",
                f"--recipe_name={RECIPE_NAME}",
                "--num_gpus",
                "8",
                "--retries",
                "0",
            ],
        )

    def test_passthrough_after_separator(self):
        cmd = build_cluster_command(RECIPE_B64, RECIPE_NAME, 1, 0, ["--wandb_project=me"])
        self.assertEqual(cmd[-2:], ["--", "--wandb_project=me"])

    def test_retries_forwarded_before_passthrough(self):
        cmd = build_cluster_command(RECIPE_B64, RECIPE_NAME, 1, 10, ["a=1"])
        self.assertEqual(cmd[-4:], ["--retries", "10", "--", "a=1"])

    def test_explicit_zero_is_forwarded_before_passthrough(self) -> None:
        cmd = build_cluster_command(RECIPE_B64, RECIPE_NAME, 1, 0, ["a=1"])
        self.assertEqual(cmd[-4:], ["--retries", "0", "--", "a=1"])

    def test_generated_local_command_round_trips_concrete_retry_budget(self) -> None:
        for retries in (0, 4):
            with self.subTest(retries=retries):
                cmd = build_cluster_command(RECIPE_B64, RECIPE_NAME, 1, retries, [])
                with patch("dextrah.training.launch.run_local", return_value=0) as run:
                    self.assertEqual(main(cmd[3:]), 0)
                self.assertEqual(run.call_args.args[0].retries, retries)


class TestBuildJobs(unittest.TestCase):
    def setUp(self):
        self.recipe = load_recipe("configs/train/lift/kuka_allegro_lift_teacher.yaml")

    def test_stage_is_forwarded_to_the_cluster_command(self):
        [(_, command)] = build_jobs(make_args(stage="ppo"), self.recipe, RECIPE_B64, ())
        self.assertEqual(command[command.index("--stage") + 1], "ppo")
        [(_, plain)] = build_jobs(make_args(), self.recipe, RECIPE_B64, ())
        self.assertNotIn("--stage", plain)

    def test_single_job_composition(self):
        args = make_args(passthrough=["--wandb_project=me"])
        [(name, command)] = build_jobs(args, self.recipe, RECIPE_B64, ())
        self.assertEqual(name, "ka_teacher")
        self.assertEqual(command[:3], ["python", "-m", "dextrah.training.launch"])
        self.assertEqual(command[command.index("--num_gpus") + 1], "8")
        self.assertEqual(command[-2:], ["--", "--wandb_project=me"])

    def test_teacher_recipe_mounts_nothing(self):
        self.assertEqual(submission_mounts(make_args(), self.recipe), [])

    def test_recipe_mounts_then_cli_mounts_in_order(self):
        recipe = replace(self.recipe, mounts=[RECIPE_MOUNT])
        extra = ["swift://bucket/models/:dex/models", "swift://bucket/data/:/mnt/data"]
        self.assertEqual(len(recipe.mounts), 1)
        self.assertEqual(
            submission_mounts(make_args(mount=extra), recipe), [*recipe.mounts, *extra]
        )

    def test_cli_mount_cannot_shadow_recipe_destination(self):
        recipe = replace(self.recipe, mounts=[RECIPE_MOUNT])
        recipe_destination = recipe.mounts[0].rpartition(":")[2]
        destinations = (
            f"/root/dex_ws/{recipe_destination}",
            f"/root/dex_ws/{recipe_destination}/nested",
            "/root/dex_ws/dex/src/dextrah/assets",
        )
        for destination in destinations:
            with (
                self.subTest(destination=destination),
                self.assertRaisesRegex(SubmitError, "may not shadow recipe-owned inputs"),
            ):
                submission_mounts(
                    make_args(mount=[f"swift://bucket/replacement/:{destination}"]), recipe
                )

    def test_conflicting_cli_mounts_do_not_claim_a_recipe_conflict(self) -> None:
        mounts = [
            "swift://bucket/first/:dex/runtime_assets",
            "swift://bucket/second/:dex/runtime_assets/nested",
        ]
        with self.assertRaises(SubmitError) as error:
            submission_mounts(make_args(mount=mounts), self.recipe)
        self.assertIn("overlapping mount destinations", str(error.exception))
        self.assertNotIn("recipe-owned", str(error.exception))

    def test_dex_rl_pbt_fans_out_with_native_identity(self):
        recipe = load_recipe(
            "configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml"
        )
        args = make_args(
            workflow_name="rs_dex_rl_pbt",
            pbt=True,
            pbt_root="/mnt/shared/ws",
            passthrough=["--wandb_project=dextreme"],
        )
        jobs = build_jobs(args, recipe, RECIPE_B64, ())
        self.assertEqual(len(jobs), 16)
        for i, (name, command) in enumerate(jobs):
            self.assertEqual(name, f"rs_dex_rl_pbt-policy_{i}")
            self.assertEqual(
                command[-8:],
                [
                    "--wandb_project=dextreme",
                    "pbt.enabled=true",
                    "pbt.backend=filesystem",
                    "pbt.num_policies=16",
                    f"pbt.policy_idx={i}",
                    "pbt.population_id=rs_dex_rl_pbt",
                    "pbt.workspace=/mnt/shared/ws/pbt_shared",
                    f"--experiment_name=rs_dex_rl_pbt-policy_{i}",
                ],
            )

    def test_pbt_single_policy_resubmission(self):
        recipe = load_recipe(
            "configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml"
        )
        args = make_args(workflow_name="pbt", pbt=True, pbt_root="/mnt/ws", pbt_policy_idx=3)
        [(name, command)] = build_jobs(args, recipe, RECIPE_B64, ())
        self.assertEqual(name, "pbt-policy_3")
        self.assertIn("pbt.policy_idx=3", command)

    def test_pbt_submission_accepts_the_minimum_population(self) -> None:
        base = load_recipe("configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml")
        recipe = replace(
            base,
            stages=[
                replace(base.single_stage, hydra_args={**base.hydra_args, "pbt.num_policies": 3})
            ],
        )
        args = make_args(workflow_name="pbt", pbt=True, pbt_root="/mnt/ws")
        jobs = build_jobs(args, recipe, RECIPE_B64, ())
        self.assertEqual(len(jobs), 3)
        for _, command in jobs:
            self.assertIn("pbt.num_policies=3", command)

    def test_pbt_policy_out_of_range(self):
        recipe = load_recipe(
            "configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml"
        )
        args = make_args(pbt=True, pbt_root="/mnt/ws", pbt_policy_idx=99)
        with self.assertRaisesRegex(SubmitError, "out of range"):
            build_jobs(args, recipe, RECIPE_B64, ())

    def test_pbt_requires_num_policies_in_recipe(self):
        args = make_args(pbt=True, pbt_root="/mnt/ws")
        with self.assertRaisesRegex(SubmitError, "num_policies"):
            build_jobs(args, self.recipe, RECIPE_B64, ())


class TestModeSelection(unittest.TestCase):
    RECIPE = ["--recipe_yaml", "configs/train/lift/kuka_allegro_lift_teacher.yaml"]

    def test_submit_without_profile_and_name_points_to_local(self):
        with self.assertRaisesRegex(SubmitError, r"--profile and --workflow_name.*--local"):
            main(self.RECIPE + ["--num_gpus", "1"])

    def test_the_tools_submission_flags_are_unknown(self):
        # Another submitter's flags are refused as unknown, never ignored.
        for extra in (
            ["--tools_dir", "/tmp/tools"],
            ["--tag", "t"],
            ["--build"],
            ["--base-tag", "b"],
            ["--workspace-file", "w"],
            ["--worktree", "dex=/tmp/wt"],
            ["--num_nodes", "2"],
        ):
            with self.subTest(extra=extra):
                stderr = io.StringIO()
                with self.assertRaises(SystemExit) as exit_, contextlib.redirect_stderr(stderr):
                    main(
                        self.RECIPE + PROFILE + ["--num_gpus", "1", "--workflow_name", "x", *extra]
                    )
                self.assertEqual(exit_.exception.code, 2)
                self.assertIn(f"unrecognized arguments: {extra[0]}", stderr.getvalue())

    def test_local_warns_and_ignores_submission_flags(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(
                self.RECIPE
                + ["--local", "--num_gpus", "1", "--dry-run"]
                + [*PROFILE, "--workflow_name", "x", "--seeds", "3"]
            )
        self.assertEqual(code, 0)
        output = stdout.getvalue()
        self.assertIn(
            "[launch] --local: ignoring submission flags --profile, --workflow_name, --seeds",
            output,
        )
        # The training command still rendered (dry-run of the local path).
        self.assertIn("scripts/rl/train.py", output)

    def test_local_warns_on_falsy_flag_values(self):
        # 0 is a valid --pbt_policy_idx and must still trigger the warning.
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(
                self.RECIPE + ["--local", "--num_gpus", "1", "--dry-run", "--pbt_policy_idx", "0"]
            )
        self.assertEqual(code, 0)
        self.assertIn("ignoring submission flags --pbt_policy_idx", stdout.getvalue())

    def test_local_warns_that_it_ignores_the_exec_timeout(self):
        # OSMO enforces the cap; a local run has nothing that would.
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(
                self.RECIPE + ["--local", "--num_gpus", "1", "--dry-run", "--exec_timeout", "8h"]
            )
        self.assertEqual(code, 0)
        self.assertIn("ignoring submission flags --exec_timeout", stdout.getvalue())

    def test_local_warns_on_pbt_flag(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(self.RECIPE + ["--local", "--num_gpus", "1", "--dry-run", "--pbt"])
        self.assertEqual(code, 0)
        self.assertIn("ignoring submission flags --pbt", stdout.getvalue())

    def test_local_without_submission_flags_does_not_warn(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(self.RECIPE + ["--local", "--num_gpus", "1", "--dry-run"])
        self.assertEqual(code, 0)
        self.assertNotIn("ignoring submission flags", stdout.getvalue())

    def test_local_modes_do_not_retry_by_default(self) -> None:
        for mode in ("--local", "--smoke"):
            with self.subTest(mode=mode):
                with (
                    patch("dextrah.training.launch.prepare_job_dirs"),
                    # The recipe pins store trees; this test is about retries, not the store.
                    patch("dextrah.training.launch.fetch_asset_trees"),
                    patch("dextrah.training.launch.run_training", return_value=0) as run,
                ):
                    code = main(self.RECIPE + [mode, "--num_gpus", "1"])
                self.assertEqual(code, 0)
                self.assertEqual(run.call_args.kwargs["retries"], 0)

    def test_explicit_local_retry_budget_takes_precedence(self) -> None:
        with (
            patch("dextrah.training.launch.prepare_job_dirs"),
            # The recipe pins store trees; this test is about the retry budget, not the store.
            patch("dextrah.training.launch.fetch_asset_trees"),
            patch("dextrah.training.launch.run_training", return_value=0) as run,
        ):
            code = main(self.RECIPE + ["--local", "--num_gpus", "1", "--retries", "2"])
        self.assertEqual(code, 0)
        self.assertEqual(run.call_args.kwargs["retries"], 2)

    def test_smoke_runs_locally_without_the_local_flag(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(self.RECIPE + ["--smoke", "--num_gpus", "1", "--dry-run"])
        self.assertEqual(code, 0)
        output = stdout.getvalue()
        self.assertIn("scripts/rl/train.py", output)
        self.assertIn("algo_cfg.num_updates=", output)
        self.assertNotIn("[submit]", output)

    def test_smoke_with_submission_flags_warns_and_runs_locally(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(
                self.RECIPE
                + ["--smoke", "--num_gpus", "1", "--dry-run", *PROFILE, "--workflow_name", "x"]
            )
        self.assertEqual(code, 0)
        self.assertIn("ignoring submission flags --profile, --workflow_name", stdout.getvalue())

    def test_recipe_b64_requires_local(self):
        with self.assertRaisesRegex(SubmitError, "--recipe_b64 only applies with --local"):
            main(
                ["--recipe_b64", "eA==", "--recipe_name", "r.yaml"]
                + ["--num_gpus", "1", *PROFILE, "--workflow_name", "x"]
            )


class TestMain(unittest.TestCase):
    BASE = [
        *PROFILE,
        "--workflow_name",
        "ka_teacher",
        "--num_gpus",
        "1",
        "--recipe_yaml",
        "configs/train/lift/kuka_allegro_lift_teacher.yaml",
    ]

    def test_pbt_and_seeds_are_mutually_exclusive(self):
        with self.assertRaisesRegex(SubmitError, "mutually exclusive"):
            main(self.BASE + ["--pbt", "--pbt_root", "/mnt/ws", "--seeds", "3"])

    def test_pbt_requires_root(self):
        with self.assertRaisesRegex(SubmitError, "--pbt_root"):
            main(self.BASE + ["--pbt"])

    def test_pbt_flags_require_pbt(self):
        with self.assertRaisesRegex(SubmitError, "only apply with --pbt"):
            main(self.BASE + ["--pbt_policy_idx", "3"])

    def test_mount_requires_url_and_path(self):
        for mount in (
            "swift://bucket/path/",  # bare URL, no destination
            "swift://host:9000/bucket",  # bare URL whose port looks like a separator
            "swift://bucket/path/:",  # empty destination
            "swift://bucket/path/://double",
            "bucket/path/:dex/data",  # no scheme
        ):
            with self.subTest(mount=mount):
                with self.assertRaisesRegex(RecipeError, "--mount: mount must be URL:PATH"):
                    main(self.BASE + ["--mount", mount, "--dry-run"])

    def test_pbt_rejects_runtime_population_size_override(self):
        argv = [
            *PROFILE,
            "--workflow_name",
            "rs-pbt",
            "--num_gpus",
            "8",
            "--recipe_yaml",
            "configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml",
            "--pbt",
            "--pbt_root",
            "/mnt/ws",
            "--dry-run",
        ]
        with self.assertRaisesRegex(SubmitError, "structural overrides"):
            main(argv + ["--", "pbt.num_policies=8"])

    def test_pbt_rejects_root_assignment_and_delete_override_bypasses(self):
        argv = [
            *PROFILE,
            "--workflow_name",
            "rs-pbt",
            "--num_gpus",
            "8",
            "--recipe_yaml",
            "configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml",
            "--pbt",
            "--pbt_root",
            "/mnt/ws",
            "--dry-run",
        ]
        for override in (
            "pbt={enabled:false,num_policies:8}",
            "++pbt={enabled:false}",
            "~pbt",
            "~pbt.enabled",
            "pbt.generation=9",
        ):
            with self.subTest(override=override):
                with self.assertRaisesRegex(SubmitError, "structural overrides"):
                    main(argv + ["--", override])

    def test_pbt_population_size_must_be_one_exact_integer_declaration(self):
        base = load_recipe("configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml")
        for value in (True, 1, 2, 2.5, "16"):
            with self.subTest(value=value):
                recipe = replace(
                    base,
                    stages=[
                        replace(
                            base.single_stage,
                            hydra_args={**base.hydra_args, "pbt.num_policies": value},
                        )
                    ],
                )
                with self.assertRaisesRegex(SubmitError, "integer >= 3"):
                    pbt_num_policies(recipe)

        duplicate = replace(
            base,
            stages=[
                replace(
                    base.single_stage,
                    hydra_args={
                        **base.hydra_args,
                        "+pbt.num_policies": 16,
                    },
                )
            ],
        )
        with self.assertRaisesRegex(SubmitError, "exactly one normalized"):
            pbt_num_policies(duplicate)

    def test_dry_run_submits_with_the_default_cluster_retries(self):
        submission, dry_run = submitted(self.BASE + ["--dry-run"])
        self.assertTrue(dry_run)
        [job] = submission.jobs
        self.assertEqual(job.name, "ka_teacher")
        self.assertIn("--recipe_b64=", job.command)
        self.assertIn(f"--retries {DEFAULT_CLUSTER_RETRIES}", job.command)

    def test_explicit_zero_disables_default_cluster_retries(self) -> None:
        submission, _ = submitted(self.BASE + ["--dry-run", "--retries", "0"])
        [job] = submission.jobs
        self.assertIn("--retries 0", job.command)

    def test_negative_retries_are_rejected(self) -> None:
        with self.assertRaisesRegex(RecipeError, "--retries must be non-negative"):
            main(self.BASE + ["--retries", "-1"])


class TestProfileSubmission(unittest.TestCase):
    """The launcher submits through dextrah.osmo with a site profile."""

    RECIPE = "configs/train/lift/kuka_allegro_lift_teacher.yaml"
    BASE = ["--recipe_yaml", RECIPE, "--num_gpus", "4", "--workflow_name", "ka_teacher"]
    PROFILE = PROFILE

    def test_a_profile_is_required(self):
        with self.assertRaisesRegex(SubmitError, r"requires --profile — pass --local"):
            main(self.BASE)

    def test_zero_seeds_are_refused_not_rounded_up(self):
        with self.assertRaisesRegex(SubmitError, "--seeds must be a positive integer, got 0"):
            main(self.BASE + self.PROFILE + ["--seeds", "0", "--dry-run"])

    def test_the_submission_carries_the_job_and_the_flags(self):
        submission, dry_run = submitted(
            self.BASE
            + self.PROFILE
            + ["--pool", "p", "--cpu", "60", "--memory", "480Gi", "--seeds", "3", "--dry-run"]
            + ["--exec_timeout", "8h"]
            + ["--mount", "swift://bucket/data/:dex/data", "--allow_dirty"]
            + ["--", "--wandb_project=me"]
        )
        self.assertTrue(dry_run)
        self.assertEqual(submission.checkout, REPO_ROOT)
        self.assertEqual(submission.profile.pool, "my-pool")
        self.assertEqual(
            (submission.pool, submission.cpu, submission.memory, submission.seeds),
            ("p", 60, "480Gi", 3),
        )
        self.assertEqual(submission.exec_timeout, "8h")
        self.assertTrue(submission.allow_dirty)
        [job] = submission.jobs
        self.assertEqual(job.name, "ka_teacher")
        self.assertIn("python -m dextrah.training.launch --local --recipe_b64=", job.command)
        self.assertTrue(job.command.endswith("-- --wandb_project=me"))
        self.assertEqual([str(m) for m in submission.mounts], ["swift://bucket/data/:dex/data"])
        self.assertEqual(submission.shipped, [load_recipe(self.RECIPE).path])

    def test_a_job_reading_public_hf_trees_is_anonymous_by_default(self) -> None:
        submission, _ = submitted(self.BASE + self.PROFILE + ["--dry-run"])
        self.assertEqual(submission.credential_mounts, {})
        [job] = submission.jobs
        self.assertTrue(
            job.command.startswith(
                "HF_HUB_CACHE=/tmp/huggingface-hub python -m dextrah.training.launch --local "
            )
        )
        self.assertNotIn("HF_TOKEN_PATH=", job.command)

    def test_a_job_reading_hf_trees_can_request_the_read_token(self) -> None:
        submission, _ = submitted(self.BASE + self.PROFILE + ["--hf_token", "--dry-run"])
        self.assertEqual(submission.credential_mounts, {"hf-token": "/tmp/hf-token"})
        [job] = submission.jobs
        self.assertTrue(
            job.command.startswith(
                "HF_TOKEN_PATH=/tmp/hf-token/token HF_HUB_CACHE=/tmp/huggingface-hub "
                "python -m dextrah.training.launch --local "
            )
        )

    def test_an_explicit_hf_token_requires_a_registered_credential(self) -> None:
        submission, _ = submitted(self.BASE + self.PROFILE + ["--hf_token", "--dry-run"])
        with patch("dextrah.osmo.submit.osmo", return_value="NAME TYPE\nwandb-auth GENERIC\n"):
            with self.assertRaisesRegex(SubmitError, r"hf-token.*not registered"):
                check_registered(submission.credential_mounts)

    def test_a_job_refuses_a_swift_asset_tree(self):
        root = "swift://host/AUTH_x/assets/robots/robot/v1"
        with self.assertRaisesRegex(RecipeError, "hf://"):
            submitted(self.BASE + self.PROFILE + ["--dry-run", "--", f"--asset_tree=robot={root}"])

    def test_pbt_submits_one_job_per_policy(self):
        recipe = "configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml"
        submission, _ = submitted(
            ["--recipe_yaml", recipe, "--num_gpus", "8", "--workflow_name", "sweep"]
            + self.PROFILE
            + ["--pbt", "--pbt_root", "/mnt/ws", "--dry-run"]
        )
        names = [job.name for job in submission.jobs]
        self.assertEqual(names, [f"sweep-policy_{i}" for i in range(len(names))])
        self.assertEqual(len(names), pbt_num_policies(load_recipe(recipe)))
        self.assertTrue(all("pbt.policy_idx=" in job.command for job in submission.jobs))
        self.assertFalse(submission.require_dep_commits)

    def test_a_resubmitted_policy_must_pin_its_populations_dependencies(self):
        recipe = "configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml"
        commit = "c" * 40
        submission, _ = submitted(
            ["--recipe_yaml", recipe, "--num_gpus", "8", "--workflow_name", "sweep"]
            + self.PROFILE
            + ["--pbt", "--pbt_root", "/mnt/ws", "--pbt_policy_idx", "2", "--dry-run"]
            + ["--dep_commit", f"dex-rl={commit}"]
        )
        self.assertEqual([job.name for job in submission.jobs], ["sweep-policy_2"])
        self.assertTrue(submission.require_dep_commits)
        self.assertEqual(submission.dep_commits, {"dex-rl": commit})

    def test_a_dep_commit_is_name_equals_commit_once_per_repo(self):
        for extra in (["dex-rl"], ["=abc"], [f"dex-rl={'c' * 40}", "--dep_commit", "dex-rl=d"]):
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(SubmitError, "give NAME=COMMIT, once per repo"):
                    main(self.BASE + self.PROFILE + ["--dry-run", "--dep_commit", *extra])


if __name__ == "__main__":
    unittest.main()
