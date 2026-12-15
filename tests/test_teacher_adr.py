"""Unit tests for pinning a distillation student's ADR to its teacher's."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

from dextrah.compat.isaaclab_cfg import configclass
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, sidecar_path
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.training.teacher_adr import (
    explicit_adr_start,
    pin_env_adr_to_teacher,
    pin_student_adr,
    teacher_adr_increments,
)


@configclass
class _ProgramCfg(ProgramEnvCfg):
    """A bare program cfg: the pin reads only its curriculum fields."""

    num_adr_increments: int = 50


@configclass
class _MaxStartProgramCfg(_ProgramCfg):
    """A task that explicitly starts at its maximum ADR level."""

    start_at_max_adr: bool = True


def _env_cfg(**overrides) -> SimpleNamespace:
    fields = {
        "start_at_max_adr": False,
        "num_adr_increments": 50,
        "starting_adr_increments": 0,
        "enable_adr_advancement": True,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class _SidecarCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ckpt = os.path.join(self._tmp.name, "last_teacher_ep_2500.pth")
        open(self.ckpt, "wb").close()

    def tearDown(self):
        self._tmp.cleanup()

    def write_sidecar(self, adr_level) -> None:
        CheckpointMetadata(adr_level=adr_level).save(sidecar_path(self.ckpt))


class TestTeacherAdrIncrements(_SidecarCase):
    def test_reads_integral_level(self):
        self.write_sidecar(19.0)
        self.assertEqual(teacher_adr_increments(self.ckpt), 19)

    PURPOSE = "a distillation student takes its ADR level from the teacher checkpoint's sidecar"

    def test_missing_sidecar_raises(self):
        with self.assertRaisesRegex(
            FileNotFoundError, f"no CheckpointMetadata sidecar at .*: {self.PURPOSE}"
        ):
            teacher_adr_increments(self.ckpt)

    def test_missing_adr_level_raises(self):
        self.write_sidecar(None)
        with self.assertRaisesRegex(ValueError, f"carries no adr_level: {self.PURPOSE}"):
            teacher_adr_increments(self.ckpt)

    def test_fractional_level_raises(self):
        self.write_sidecar(18.5)
        with self.assertRaisesRegex(ValueError, f"not an ADR increment count: {self.PURPOSE}"):
            teacher_adr_increments(self.ckpt)

    def test_non_finite_level_raises(self):
        for level in (float("nan"), float("inf")):
            self.write_sidecar(level)
            with (
                self.subTest(level=level),
                self.assertRaisesRegex(ValueError, "not an ADR increment count"),
            ):
                teacher_adr_increments(self.ckpt)


class TestPinEnvAdrToTeacher(_SidecarCase):
    def test_pins_start_and_freezes_advancement(self):
        self.write_sidecar(19.0)
        cfg = _env_cfg()
        self.assertEqual(pin_env_adr_to_teacher(cfg, self.ckpt), 19)
        self.assertEqual(cfg.starting_adr_increments, 19)
        self.assertFalse(cfg.enable_adr_advancement)

    def test_max_level_teacher_pins_at_max(self):
        self.write_sidecar(50.0)
        cfg = _env_cfg()
        pin_env_adr_to_teacher(cfg, self.ckpt)
        self.assertEqual(cfg.starting_adr_increments, 50)

    def test_start_at_max_adr_conflict_raises(self):
        self.write_sidecar(19.0)
        cfg = _env_cfg(start_at_max_adr=True)
        with self.assertRaisesRegex(
            ValueError, "start_at_max_adr=True on a distillation student whose task states False"
        ):
            pin_env_adr_to_teacher(cfg, self.ckpt)
        self.assertEqual(cfg.starting_adr_increments, 0)
        self.assertTrue(cfg.enable_adr_advancement)

    def test_level_beyond_curriculum_raises(self):
        self.write_sidecar(60.0)
        with self.assertRaisesRegex(ValueError, "outside this env's curriculum"):
            pin_env_adr_to_teacher(_env_cfg(), self.ckpt)

    def test_missing_sidecar_leaves_cfg_untouched(self):
        cfg = _env_cfg()
        with self.assertRaises(FileNotFoundError):
            pin_env_adr_to_teacher(cfg, self.ckpt)
        self.assertEqual(cfg.starting_adr_increments, 0)
        self.assertTrue(cfg.enable_adr_advancement)


class TestPinProgramEnvCfg(_SidecarCase):
    """A program cfg pins through the protocol's resolve_adr_start, refuses a
    start_at_max_adr off the task's own and logs like the external-task path."""

    def test_pins_start_and_freezes_advancement(self):
        self.write_sidecar(19.0)
        cfg = _ProgramCfg()
        self.assertEqual(pin_env_adr_to_teacher(cfg, self.ckpt), 19)
        self.assertEqual(cfg.starting_adr_increments, 19)
        self.assertFalse(cfg.enable_adr_advancement)

    def test_start_at_max_adr_conflict_raises(self):
        self.write_sidecar(19.0)
        cfg = _ProgramCfg()
        cfg.start_at_max_adr = True
        with self.assertRaisesRegex(
            ValueError, "start_at_max_adr=True on a distillation student whose task states False"
        ):
            pin_env_adr_to_teacher(cfg, self.ckpt)
        self.assertEqual(cfg.starting_adr_increments, 0)
        self.assertTrue(cfg.enable_adr_advancement)

    def test_level_beyond_curriculum_raises(self):
        self.write_sidecar(60.0)
        cfg = _ProgramCfg()
        with self.assertRaisesRegex(ValueError, "outside this env's curriculum 0..50"):
            pin_env_adr_to_teacher(cfg, self.ckpt)
        self.assertEqual(cfg.starting_adr_increments, 0)
        self.assertTrue(cfg.enable_adr_advancement)

    def test_logs_the_external_task_paths_line_when_the_start_is_the_teachers(self):
        self.write_sidecar(19.0)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            pin_env_adr_to_teacher(_ProgramCfg(), self.ckpt)
        self.assertEqual(
            out.getvalue().strip(),
            "[INFO] Student ADR pinned to the teacher's: starting_adr_increments=19, "
            f"enable_adr_advancement=False (from {sidecar_path(self.ckpt)})",
        )

    def test_a_run_clearing_the_tasks_max_start_raises(self):
        self.write_sidecar(19.0)
        cfg = _MaxStartProgramCfg()
        cfg.start_at_max_adr = False
        with self.assertRaisesRegex(
            ValueError, "start_at_max_adr=False on a distillation student whose task states True"
        ):
            pin_env_adr_to_teacher(cfg, self.ckpt)
        self.assertEqual(cfg.starting_adr_increments, 0)
        self.assertTrue(cfg.enable_adr_advancement)

    def test_task_stated_max_start_lifts_the_start_to_max_and_still_freezes(self):
        # An explicit maximum start still range-checks the teacher level,
        # advancement still goes off, and the log says the student is not at the
        # teacher's level, and what moved it.
        self.write_sidecar(19.0)
        cfg = _MaxStartProgramCfg()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(pin_env_adr_to_teacher(cfg, self.ckpt), 50)
        self.assertEqual(cfg.starting_adr_increments, 50)
        self.assertFalse(cfg.enable_adr_advancement)
        line = out.getvalue().strip()
        self.assertNotIn("pinned to the teacher's", line)
        self.assertIn("the task's start_at_max_adr lifts the start to max", line)
        self.assertIn("starting_adr_increments=50", line)
        self.assertIn(f"past the teacher's level 19 (from {sidecar_path(self.ckpt)})", line)
        self.assertIn("enable_adr_advancement=False", line)

    def test_task_stated_max_start_does_not_skip_the_range_check(self):
        self.write_sidecar(60.0)
        cfg = _MaxStartProgramCfg()
        with self.assertRaisesRegex(ValueError, "outside this env's curriculum 0..50"):
            pin_env_adr_to_teacher(cfg, self.ckpt)
        self.assertEqual(cfg.starting_adr_increments, 0)
        self.assertTrue(cfg.enable_adr_advancement)

    def test_missing_sidecar_leaves_cfg_untouched(self):
        cfg = _ProgramCfg()
        with self.assertRaises(FileNotFoundError):
            pin_env_adr_to_teacher(cfg, self.ckpt)
        self.assertEqual(cfg.starting_adr_increments, 0)
        self.assertTrue(cfg.enable_adr_advancement)


class TestPinStudentAdr(_SidecarCase):
    """A student with no stated start is pinned to its teacher's level; one that states its
    start is held there, advancement off, without its teacher's sidecar."""

    STATED = ["env.num_envs=4", "env.starting_adr_increments=20"]

    def test_no_stated_start_pins_to_the_teachers_level(self):
        self.write_sidecar(19.0)
        cfg = _ProgramCfg()
        pin_student_adr(cfg, self.ckpt, ["env.num_envs=4"])
        self.assertEqual(cfg.starting_adr_increments, 19)
        self.assertFalse(cfg.enable_adr_advancement)

    def test_a_stated_start_is_held_frozen_without_the_teachers_sidecar(self):
        for cfg in (_ProgramCfg(starting_adr_increments=20), _env_cfg(starting_adr_increments=20)):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                pin_student_adr(cfg, self.ckpt, self.STATED)
            self.assertEqual(cfg.starting_adr_increments, 20)
            self.assertFalse(cfg.enable_adr_advancement)
            self.assertEqual(
                out.getvalue().strip(),
                "[INFO] Student ADR held at the run's stated start: starting_adr_increments=20, "
                "enable_adr_advancement=False (the teacher checkpoint's level is not read)",
            )

    def test_a_stated_start_still_refuses_a_moved_max_start(self):
        for cfg in (
            _ProgramCfg(start_at_max_adr=True),
            _MaxStartProgramCfg(start_at_max_adr=False),
        ):
            with self.assertRaisesRegex(ValueError, "on a distillation student whose task states"):
                pin_student_adr(cfg, self.ckpt, self.STATED)
            self.assertTrue(cfg.enable_adr_advancement)

    def test_a_stated_start_on_a_max_start_task_logs_the_lift_to_max(self):
        cfg = _MaxStartProgramCfg(starting_adr_increments=20)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            pin_student_adr(cfg, self.ckpt, self.STATED)
        self.assertFalse(cfg.enable_adr_advancement)
        self.assertEqual(
            out.getvalue().strip(),
            "[INFO] Student ADR: the task's start_at_max_adr lifts the run's stated start 20 to "
            "max, starting_adr_increments=50, enable_adr_advancement=False (the teacher "
            "checkpoint's level is not read)",
        )

    def test_a_run_that_states_advancement_is_refused(self):
        self.write_sidecar(19.0)
        for tokens in (
            ["env.enable_adr_advancement=True"],
            self.STATED + ["++env.enable_adr_advancement=False"],
        ):
            cfg = _ProgramCfg()
            with self.assertRaisesRegex(ValueError, "a distillation student never advances ADR"):
                pin_student_adr(cfg, self.ckpt, tokens)
            self.assertEqual(cfg.starting_adr_increments, 0)
            self.assertTrue(cfg.enable_adr_advancement)


if __name__ == "__main__":
    unittest.main()


class TestExplicitAdrStart(unittest.TestCase):
    def test_finds_the_start_override_in_any_hydra_spelling(self):
        for token in (
            "env.starting_adr_increments=20",
            "+env.starting_adr_increments=20",
            "++env.starting_adr_increments=0",
        ):
            self.assertEqual(explicit_adr_start(["env.num_envs=4", token]), token)

    def test_other_env_args_do_not_count(self):
        self.assertIsNone(
            explicit_adr_start(["env.enable_adr_advancement=false", "env.starting_adr_increments"])
        )
        self.assertIsNone(explicit_adr_start([]))


class TestImportStaysKitFree(unittest.TestCase):
    """The training host imports this module in its early launcher block,
    ahead of the task/config imports (``scripts/rl/train.py``), and starts
    Kit in-process after that block for ``--task_module`` runs: pip OpenUSD
    loaded there puts a second native USD library under Isaac Sim. The
    protocol module is imported where the pin runs, not at module scope."""

    def test_importing_teacher_adr_loads_neither_pxr_nor_isaaclab(self):
        probe = (
            "import sys, dextrah.training.teacher_adr; "
            "print(sorted(name for name in sys.modules "
            "if name == 'pxr' or name.startswith(('pxr.', 'isaaclab'))))"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, check=True
        )
        self.assertEqual(result.stdout.strip(), "[]")
