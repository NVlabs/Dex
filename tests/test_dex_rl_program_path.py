"""dex_rl <-> program contract points, Isaac-free.

Pins the seams scripts/rl/train.py relies on:

- the program env cfg constructs standalone and ``build_program`` builds
  the program on the fake-env pattern (dextrah's host dispatches on
  ``isinstance(cfg, ProgramEnvCfg)``; dex_rl never sees that cfg type);
- the rank-0 deployment-plan export;
- the artifacts resolver returns the ResolvedArtifacts dataclass with
  ``deployment_plan`` for a dex_rl run layout.

The per-save checkpoint sidecar dispatch (``from_program`` / ``from_graph``)
is pinned in ``tests/test_dex_rl_artifacts.py``, on the env classes.
"""

import json
import os
import tempfile
from types import SimpleNamespace

import pytest
import torch

from dextrah.deployment.artifacts import (
    DEPLOYMENT_PLAN_FILE,
    ResolvedArtifacts,
    resolve_from_local_dir,
)
from dextrah.envs.program_env_cfg import ProgramEnvCfg, program_physics_backend
from dextrah.program.deploy import NO_DEPLOY, declared_plan
from dextrah.robots.base import RobotProfile
from dextrah.training.dex_rl_artifacts import deployment_files
from tests.program.mini_program import mini_program

N = 4


# ── (a) the program env cfg on the fake-env pattern ─────────────────────


class TestProgramEnvCfgBuild:
    def _fake_env(self, cfg):
        cfg.scene.num_envs = N
        cfg.sim.device = "cpu"
        # any run may override the object source; primitives keep the
        # build Isaac-free (same choice as tests/test_program_lift.py)
        cfg.objects.use_mesh = False
        # the renderer preset hydra resolves before a real build (the builders read its type)
        cfg.renderer_cfg = cfg.renderer_cfg.default
        cfg.sim.physics = cfg.sim.physics.default  # likewise the physics preset
        profile = RobotProfile(cfg.profile_cfg)
        profile.load_urdf()
        return SimpleNamespace(
            cfg=cfg,
            profile=profile,
            num_envs=N,
            device="cpu",
            physics_backend=program_physics_backend(cfg),
            episode_length_buf=torch.zeros(N, dtype=torch.long),
            max_episode_length=600,
        )

    def test_lift_cfg_builds_program(self):
        from dextrah.envs.kuka_allegro.lift.program_env_cfg import (
            DextrahKukaAllegroLiftProgramEnvCfg,
        )

        cfg = DextrahKukaAllegroLiftProgramEnvCfg()
        assert isinstance(cfg, ProgramEnvCfg)

        env = self._fake_env(cfg)
        program = cfg.build_program(env)
        for entry in (
            "pre_physics_step",
            "apply_action",
            "get_dones",
            "get_rewards",
            "get_observations",
        ):
            assert callable(getattr(program, entry))
        # the teacher is explicitly marked NO_DEPLOY — declared_plan
        # accepts it (returns None) instead of raising
        assert program.deployment_plan is NO_DEPLOY
        assert declared_plan(program, "lift") is None


# ── (b) the rank-0 plan export dex_rl runs ───────────────────────────────


class TestPlanExport:
    def test_declared_plan_exports_json(self) -> None:
        env = SimpleNamespace(program=mini_program(), cfg=ProgramEnvCfg(sim_dt=0.005, decimation=4))
        files = deployment_files(env, task="DexRl-Test", env_hydra_args=[])
        plan = json.loads(files[DEPLOYMENT_PLAN_FILE])
        assert plan["processes"]["fabric"]["outputs"] == {
            "joint_target": "targets.out",
            "fabric_q": "fabric.q",
        }

    def test_no_deploy_skips_export(self, capsys: pytest.CaptureFixture[str]) -> None:
        program = mini_program(deployment_plan=NO_DEPLOY)
        env = SimpleNamespace(program=program, cfg=ProgramEnvCfg(sim_dt=0.005, decimation=4))
        files = deployment_files(env, task="DexRl-Test", env_hydra_args=[])
        assert DEPLOYMENT_PLAN_FILE not in files
        assert "task DexRl-Test is marked NO_DEPLOY" in capsys.readouterr().out

    def test_undeclared_plan_raises(self) -> None:
        program = mini_program(deployment_plan=None)
        env = SimpleNamespace(program=program, cfg=ProgramEnvCfg(sim_dt=0.005, decimation=4))
        with pytest.raises(ValueError, match="NO_DEPLOY"):
            deployment_files(env, task="DexRl-Test", env_hydra_args=[])


# ── (c) the resolver schema for a dex_rl run layout ──────────────────────


class TestDexRlResolverPlan:
    def _write_layout(self, run_dir, with_plan):
        configs_dir = os.path.join(run_dir, "configs")
        nn_dir = os.path.join(run_dir, "nn")
        os.makedirs(configs_dir)
        os.makedirs(nn_dir)
        with open(os.path.join(configs_dir, "dex_rl_exp.yaml"), "w", encoding="utf-8") as f:
            f.write("algorithm: ppo\ntask: TestTask\n")
        with open(os.path.join(nn_dir, "latest_test.pth"), "wb"):
            pass
        if with_plan:
            with open(os.path.join(run_dir, "deployment_plan.json"), "w", encoding="utf-8") as f:
                json.dump({"processes": {}}, f)

    def test_plan_present_resolves_path(self):
        with tempfile.TemporaryDirectory() as run_dir:
            self._write_layout(run_dir, with_plan=True)
            resolved = resolve_from_local_dir(run_dir)
            assert isinstance(resolved, ResolvedArtifacts)
            assert resolved.deployment_plan == os.path.join(run_dir, "deployment_plan.json")

    def test_plan_absent_is_explicit_none(self):
        with tempfile.TemporaryDirectory() as run_dir:
            self._write_layout(run_dir, with_plan=False)
            resolved = resolve_from_local_dir(run_dir)
            assert isinstance(resolved, ResolvedArtifacts)
            # the schema hole 2.9 closed: the key EXISTS and is None,
            # never silently missing
            assert resolved.deployment_plan is None
