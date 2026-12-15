"""Unit tests for deployment artifact consumption (env args, run resolution, timing)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import yaml

from dextrah.deployment.artifacts import (
    ENV_HYDRA_ARGS_FILE,
    _resolve_dex_rl_wandb,
    control_timing_from_manifest,
    is_env_hydra_arg,
    resolve_from_local_dir,
    resolve_from_wandb,
    split_env_hydra_args,
)
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, sidecar_path
from dextrah.deployment.manifest import (
    DEPLOYMENT_MANIFEST_FILE,
    DEPLOYMENT_MANIFEST_VERSION,
    DeploymentManifest,
)
from dextrah.deployment.yaml_utils import load_yaml_config


class TestLoadYamlConfig(unittest.TestCase):
    def _load(self, contents: str) -> dict:
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(contents)
            path = f.name
        try:
            return load_yaml_config(path)
        finally:
            os.unlink(path)

    def test_python_tuple_tag_is_loaded_without_enabling_unsafe_tags(self):
        loaded = self._load("layers: !!python/tuple\n- 0\n- 1\n")
        self.assertEqual(loaded["layers"], (0, 1))

        with self.assertRaises(yaml.constructor.ConstructorError):
            self._load("value: !!python/object/apply:builtins.str [unsafe]\n")


class TestDexRlArtifacts(unittest.TestCase):
    @staticmethod
    def _wandb_file(name: str, contents: str | bytes) -> Mock:
        wandb_file = Mock()
        wandb_file.name = name

        def download(*, root: str, replace: bool) -> None:
            del replace
            path = os.path.join(root, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            mode = "wb" if isinstance(contents, bytes) else "w"
            with open(path, mode) as file:
                file.write(contents)

        wandb_file.download.side_effect = download
        return wandb_file

    def test_wandb_cold_cache_downloads_paired_checkpoint_metadata(self):
        with tempfile.TemporaryDirectory() as run_dir:
            config = self._wandb_file(
                "configs/dex_rl_exp.yaml",
                "algorithm: ppo\ntask: TestTask\nexperiment_name: test\n",
            )
            files = [
                config,
                self._wandb_file("nn/latest_test.pth", b"checkpoint"),
                self._wandb_file("nn/latest_test_meta.pkl", b"metadata"),
                self._wandb_file("deployment_plan.json", b"{}"),
                self._wandb_file(
                    DEPLOYMENT_MANIFEST_FILE,
                    "version: 1\n"
                    "framework: dex_rl\n"
                    "policy_config: configs/dex_rl_exp.yaml\n"
                    "physics_dt: 0.008333333333333333\n"
                    "env_decimation: 2\n",
                ),
            ]
            handler = SimpleNamespace(
                save_dir=run_dir,
                run=SimpleNamespace(files=lambda: files),
            )

            resolved = _resolve_dex_rl_wandb(handler, config)

            expected_checkpoint = os.path.join(run_dir, "nn/latest_test.pth")
            self.assertEqual(resolved.checkpoint, expected_checkpoint)
            self.assertEqual(
                resolved.checkpoint_metadata,
                sidecar_path(expected_checkpoint),
            )

    def test_resolves_paired_checkpoint_metadata_when_present(self):
        with tempfile.TemporaryDirectory() as run_dir:
            configs_dir = os.path.join(run_dir, "configs")
            nn_dir = os.path.join(run_dir, "nn")
            os.makedirs(configs_dir)
            os.makedirs(nn_dir)

            cfg_path = os.path.join(configs_dir, "dex_rl_exp.yaml")
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write("algorithm: ppo\ntask: TestTask\n")
            checkpoint = os.path.join(nn_dir, "last_test.pth")
            with open(checkpoint, "wb"):
                pass
            manifest_path = os.path.join(run_dir, DEPLOYMENT_MANIFEST_FILE)
            DeploymentManifest(
                version=DEPLOYMENT_MANIFEST_VERSION,
                framework="dex_rl",
                policy_config="configs/dex_rl_exp.yaml",
                physics_dt=1.0 / 120.0,
                env_decimation=2,
            ).save(manifest_path)

            resolved = resolve_from_local_dir(run_dir)
            self.assertIsNone(resolved.checkpoint_metadata)
            self.assertEqual(resolved.deployment_manifest, manifest_path)
            self.assertFalse(hasattr(resolved, "is_vision"))

            metadata_path = sidecar_path(checkpoint)
            CheckpointMetadata(adr_level=12.0).save(metadata_path)
            resolved = resolve_from_local_dir(run_dir)

            self.assertEqual(resolved.checkpoint_metadata, metadata_path)

    def test_prefers_latest_checkpoint_over_best(self):
        with tempfile.TemporaryDirectory() as run_dir:
            configs_dir = os.path.join(run_dir, "configs")
            nn_dir = os.path.join(run_dir, "nn")
            os.makedirs(configs_dir)
            os.makedirs(nn_dir)
            with open(
                os.path.join(configs_dir, "dex_rl_exp.yaml"),
                "w",
                encoding="utf-8",
            ) as file:
                file.write("algorithm: ppo\ntask: TestTask\n")
            best = os.path.join(nn_dir, "best_test.pth")
            latest = os.path.join(nn_dir, "latest_test.pth")
            with open(best, "wb"), open(latest, "wb"):
                pass

            resolved = resolve_from_local_dir(run_dir)

            self.assertEqual(resolved.checkpoint, latest)

    def test_selects_periodic_checkpoint_by_numeric_update(self):
        with tempfile.TemporaryDirectory() as run_dir:
            configs_dir = os.path.join(run_dir, "configs")
            nn_dir = os.path.join(run_dir, "nn")
            os.makedirs(configs_dir)
            os.makedirs(nn_dir)
            with open(
                os.path.join(configs_dir, "dex_rl_exp.yaml"),
                "w",
                encoding="utf-8",
            ) as file:
                file.write("algorithm: ppo\ntask: TestTask\n")
            for name in (
                "last_test_ep_9800_rew_1.0.pth",
                "last_test_ep_10600_rew_1.0.pth",
            ):
                with open(os.path.join(nn_dir, name), "wb"):
                    pass

            resolved = resolve_from_local_dir(run_dir)

            self.assertEqual(
                os.path.basename(resolved.checkpoint),
                "last_test_ep_10600_rew_1.0.pth",
            )

    def test_rejects_bucketed_best_without_explicit_selection(self):
        with tempfile.TemporaryDirectory() as run_dir:
            configs_dir = os.path.join(run_dir, "configs")
            nn_dir = os.path.join(run_dir, "nn")
            os.makedirs(configs_dir)
            os.makedirs(nn_dir)
            with open(
                os.path.join(configs_dir, "dex_rl_exp.yaml"),
                "w",
                encoding="utf-8",
            ) as file:
                file.write("algorithm: ppo\ntask: TestTask\n")
            with open(os.path.join(nn_dir, "best_adr8_test.pth"), "wb"):
                pass

            with self.assertRaisesRegex(ValueError, "ADR bucket"):
                resolve_from_local_dir(run_dir)

    def test_rejects_unrecognized_checkpoint_names(self):
        with tempfile.TemporaryDirectory() as run_dir:
            configs_dir = os.path.join(run_dir, "configs")
            nn_dir = os.path.join(run_dir, "nn")
            os.makedirs(configs_dir)
            os.makedirs(nn_dir)
            with open(
                os.path.join(configs_dir, "dex_rl_exp.yaml"),
                "w",
                encoding="utf-8",
            ) as file:
                file.write("algorithm: ppo\ntask: TestTask\n")
            with open(os.path.join(nn_dir, "checkpoint.pth"), "wb"):
                pass

            with self.assertRaisesRegex(ValueError, "No recognized"):
                resolve_from_local_dir(run_dir)


class TestEnvironmentHydraArgs(unittest.TestCase):
    def test_identifies_scalar_and_preset_tokens(self):
        self.assertTrue(is_env_hydra_arg("env.scene.num_envs=4"))
        self.assertTrue(is_env_hydra_arg("renderer=newton_renderer"))
        self.assertTrue(is_env_hydra_arg("physics=newton_mjwarp"))
        self.assertTrue(is_env_hydra_arg("presets=adr_success_product"))
        self.assertTrue(is_env_hydra_arg("++env.scene.num_envs=4"))
        self.assertFalse(is_env_hydra_arg("+physics=newton_mjwarp"))
        self.assertFalse(is_env_hydra_arg("++renderer=newton_renderer"))
        self.assertFalse(is_env_hydra_arg("algo_cfg.minibatch_size=1"))
        self.assertFalse(is_env_hydra_arg("--distributed"))

    def test_splits_preset_selectors_from_scalar_overrides(self):
        selected, overrides = split_env_hydra_args(
            [
                "renderer=newton_renderer",
                "physics=newton_mjwarp",
                "presets=adr_success_product,eval",
                "env.scene.num_envs=3",
            ],
        )
        self.assertEqual(
            selected,
            [
                "newton_renderer",
                "newton_mjwarp",
                "adr_success_product",
                "eval",
            ],
        )
        self.assertEqual(overrides, ["env.scene.num_envs=3"])

    def test_splitter_rejects_agent_tokens(self):
        with self.assertRaisesRegex(ValueError, "non-environment"):
            split_env_hydra_args(
                ["algo_cfg.minibatch_size=1"],
            )


class TestControlTimingFromRunConfig(unittest.TestCase):
    """Training clock accessors — correctness parameters, so absence raises."""

    def test_reads_deployment_manifest(self):
        run_config = {
            "version": DEPLOYMENT_MANIFEST_VERSION,
            "framework": "dex_rl",
            "policy_config": "configs/dex_rl_exp.yaml",
            "physics_dt": 1.0 / 120.0,
            "env_decimation": 2,
        }

        physics_dt, env_decimation = control_timing_from_manifest(run_config)

        self.assertAlmostEqual(physics_dt, 1.0 / 120.0)
        self.assertEqual(env_decimation, 2)

    def test_incomplete_manifest_raises(self):
        for run_config in (
            {},
            {"framework": "dex_rl", "physics_dt": 1.0 / 120.0},
            {"env_cfg": {"sim_dt": 1.0 / 120.0, "decimation": 2}},
        ):
            with self.assertRaisesRegex(ValueError, "invalid dex-rl deployment manifest"):
                control_timing_from_manifest(run_config)


class TestRunWithoutDexRlConfig(unittest.TestCase):
    """A run without a dex-rl run config is no deployable run, locally or on wandb."""

    def test_local_directory_without_dex_rl_config_matches_no_layout(self):
        with tempfile.TemporaryDirectory() as run_dir:
            for name in ("run_config.yaml", ENV_HYDRA_ARGS_FILE):
                Path(run_dir, name).write_text("{}\n")
            Path(run_dir, "last_policy_ep_100.pth").write_bytes(b"checkpoint")
            Path(run_dir, "deployment_plan.json").write_bytes(b"{}")

            self.assertIsNone(resolve_from_local_dir(run_dir))

    def test_wandb_run_without_dex_rl_config_is_refused_by_name(self):
        files = [
            SimpleNamespace(name=name, download=Mock())
            for name in ("deployment_plan.json", ENV_HYDRA_ARGS_FILE)
        ]
        handler = SimpleNamespace(run=SimpleNamespace(files=lambda: files), save_dir="unused")
        with patch("dextrah.training.wandb_utils.WandbApiHandler", return_value=handler):
            with self.assertRaisesRegex(ValueError, "no dex-rl run config \\(dex_rl_exp.yaml\\)"):
                resolve_from_wandb("id:entity/project/run")
        for file in files:
            file.download.assert_not_called()

    def test_wandb_file_listing_failure_propagates(self):
        def files():
            raise ConnectionError("wandb unreachable")

        handler = SimpleNamespace(run=SimpleNamespace(files=files), save_dir="unused")
        with patch("dextrah.training.wandb_utils.WandbApiHandler", return_value=handler):
            with self.assertRaisesRegex(ConnectionError, "wandb unreachable"):
                resolve_from_wandb("id:entity/project/run")


def test_wandb_env_snapshot_rejects_duplicate_basenames(tmp_path):
    from dextrah.deployment.artifacts import _download_wandb_file_by_basename

    files = [
        SimpleNamespace(name=name, download=Mock())
        for name in ("configs/env_cfg.yaml", "files/configs/env_cfg.yaml")
    ]
    handler = SimpleNamespace(run=SimpleNamespace(files=lambda: files), save_dir=str(tmp_path))
    with pytest.raises(ValueError, match="Ambiguous.*env_cfg.yaml"):
        _download_wandb_file_by_basename(handler, "env_cfg.yaml")
    for file in files:
        file.download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
