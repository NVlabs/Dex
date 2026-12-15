"""Launcher command translation — the yaml is the single source every
process argv derives from; these tests pin that translation."""

import argparse
import contextlib
import os
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Iterator
from dataclasses import replace
from unittest.mock import patch

import yaml

from dextrah.deployment.artifacts import ResolvedArtifacts
from dextrah.deployment.launch import (
    _supervise,
    _teardown,
    load_deploy_config,
    resolve_run,
)
from dextrah.deployment.manifest import (
    DEPLOYMENT_MANIFEST_VERSION,
    DeploymentManifest,
)


def _resolved(**overrides) -> ResolvedArtifacts:
    defaults = ResolvedArtifacts(
        mode="dagger",
        checkpoint="/run/ckpt.pth",
        checkpoint_metadata="/run/ckpt_meta.pkl",
        deployment_plan="/run/deployment_plan.json",
        env_hydra_args=[],
        env_hydra_args_path="/run/env_hydra_args.txt",
        task="Dextrah-KukaAllegro-Pose-Lift-Distill-Program",
        agent_cfg_path="/run/configs/dex_rl_exp.yaml",
        save_dir="/run",
        deployment_manifest="/run/deployment_manifest.yaml",
    )
    return replace(defaults, **overrides)


def _cfg() -> dict:
    return {
        "wandb": {"entity": "e", "project": "p", "run": "r"},
        "plant": "sim",
        "cell": "kuka_allegro",
        "device": "cuda:0",
        "robot_shm": "program_ka_sim",
        "bind_address": "10.0.0.2",
        "cameras": {"left": 5580, "right": 5581},
    }


def _tactile_cfg() -> dict:
    cfg = _cfg()
    cfg["tactile"] = {"port": 5682}
    return cfg


@contextlib.contextmanager
def _deploy_yaml(cfg: dict) -> Iterator[str]:
    """Write cfg to a temporary deploy yaml and yield its path."""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(cfg, f)
        path = f.name
    try:
        yield path
    finally:
        os.unlink(path)


def _with_viser(cfg: dict) -> dict:
    cfg["viser"] = {
        "host": "0.0.0.0",
        "port": 8080,
        "policy_port": 5590,
        "collision_port": 5593,
        "publish_hz": 10.0,
    }
    return cfg


def _args(**overrides) -> argparse.Namespace:
    defaults = dict(
        mock=False,
        seed=None,
        lockstep="off",
        num_episodes=None,
        num_ticks=None,
        print_plan=False,
        process=None,
        child_args=[],
        loop_timing=None,
        gui=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestResolveRun(unittest.TestCase):
    def test_dex_rl_uses_deployment_manifest_as_timing_config(self):
        with tempfile.TemporaryDirectory() as run_dir:
            paths = {
                "deployment_plan": os.path.join(run_dir, "deployment_plan.json"),
                "env_hydra_args_path": os.path.join(run_dir, "env_hydra_args.txt"),
                "checkpoint": os.path.join(run_dir, "latest_policy.pth"),
                "checkpoint_metadata": os.path.join(run_dir, "latest_policy_meta.pkl"),
            }
            for path in paths.values():
                with open(path, "wb"):
                    pass
            config_dir = os.path.join(run_dir, "configs")
            os.makedirs(config_dir)
            with open(
                os.path.join(config_dir, "dex_rl_exp.yaml"),
                "w",
                encoding="utf-8",
            ) as file:
                file.write("algorithm: ppo\ntask: TestTask\n")
            manifest_path = os.path.join(run_dir, "deployment_manifest.yaml")
            DeploymentManifest(
                version=DEPLOYMENT_MANIFEST_VERSION,
                framework="dex_rl",
                policy_config="configs/dex_rl_exp.yaml",
                physics_dt=1.0 / 120.0,
                env_decimation=2,
            ).save(manifest_path)
            resolved = _resolved(
                **paths,
                mode="ppo",
                task="TestTask",
                agent_cfg_path=os.path.join(config_dir, "dex_rl_exp.yaml"),
                deployment_manifest=manifest_path,
                save_dir=run_dir,
            )

            with patch(
                "dextrah.deployment.launch.resolve_from_local_dir",
                return_value=resolved,
            ):
                result = resolve_run(_cfg())

            self.assertEqual(result.deployment_manifest, manifest_path)

    def test_dex_rl_without_manifest_fails(self):
        with tempfile.TemporaryDirectory() as run_dir:
            paths = {
                "deployment_plan": os.path.join(run_dir, "deployment_plan.json"),
                "checkpoint": os.path.join(run_dir, "latest_policy.pth"),
                "checkpoint_metadata": os.path.join(run_dir, "latest_policy_meta.pkl"),
            }
            for path in paths.values():
                with open(path, "wb"):
                    pass
            resolved = _resolved(
                **paths,
                mode="ppo",
                task="TestTask",
                deployment_manifest=None,
                save_dir=run_dir,
            )

            with (
                patch(
                    "dextrah.deployment.launch.resolve_from_local_dir",
                    return_value=resolved,
                ),
                self.assertRaisesRegex(ValueError, "deployment_manifest"),
            ):
                resolve_run(_cfg())


class TestLoadDeployConfigPlant(unittest.TestCase):
    def _load(self, cfg: dict) -> dict:
        with _deploy_yaml(cfg) as path:
            return load_deploy_config(path)

    def test_sim_is_the_one_plant(self):
        self.assertEqual(self._load(_cfg())["plant"], "sim")
        cfg = _cfg()
        cfg["plant"] = "real"
        with self.assertRaisesRegex(ValueError, r"plant='real'; expected one of \('sim',\)"):
            self._load(cfg)

    def test_tactile_requires_known_plant_and_valid_port(self) -> None:
        cfg = _tactile_cfg()
        cfg["plant"] = "no_such_plant"
        with self.assertRaisesRegex(ValueError, "expected one of"):
            self._load(cfg)

        for port in (True, 0, 65536):
            with self.subTest(port=port), self.assertRaisesRegex(ValueError, "tactile.port"):
                cfg = _tactile_cfg()
                cfg["tactile"]["port"] = port
                self._load(cfg)

    def test_tactile_accepted(self) -> None:
        self.assertEqual(self._load(_tactile_cfg())["tactile"]["port"], 5682)

    def test_tactile_rejects_missing_port(self) -> None:
        cfg = _tactile_cfg()
        del cfg["tactile"]["port"]

        with self.assertRaisesRegex(ValueError, "lacks required key: port"):
            self._load(cfg)

    def test_tactile_port_must_not_overlap_camera_ports(self) -> None:
        cfg = _tactile_cfg()
        cfg["tactile"]["port"] = cfg["cameras"]["left"]
        with self.assertRaisesRegex(ValueError, "cameras.left:.*collides with tactile.port"):
            self._load(cfg)

    def test_tactile_port_without_transport_must_not_overlap_camera_ports(self) -> None:
        # The format is unknown at load (`<side>_port` or cell-camera key):
        # the collision is refused there for both, before any run resolution.
        for key in ("left_port", "center"):
            with self.subTest(camera=key):
                cfg = _cfg()
                cfg["cameras"] = {key: 5682}
                cfg["tactile"] = {"port": 5682}
                with self.assertRaisesRegex(
                    ValueError, f"cameras.{key}: port 5682 collides with tactile.port"
                ):
                    self._load(cfg)

    def test_tactile_port_must_not_overlap_viser_ports(self) -> None:
        for viser_key, offset in (
            ("port", 0),
            ("policy_port", 0),
            ("collision_port", 0),
        ):
            with self.subTest(viser_port=viser_key, offset=offset):
                cfg = _with_viser(_tactile_cfg())
                cfg["tactile"]["port"] = cfg["viser"][viser_key] + offset

                with self.assertRaisesRegex(
                    ValueError, f"ports must be distinct.*viser.{viser_key}.*tactile.port"
                ):
                    self._load(cfg)

    def test_cameras_must_be_a_mapping(self) -> None:
        cfg = _cfg()
        cfg["cameras"] = []

        with self.assertRaisesRegex(ValueError, "cameras must be a mapping"):
            self._load(cfg)

    def test_camera_input_resolution_requires_positive_integer_pair(self) -> None:
        for value in ([480], [480, True], [480, 0], "480x640"):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "cameras.input_resolution"),
            ):
                cfg = _cfg()
                cfg["cameras"]["input_resolution"] = value
                self._load(cfg)

    def test_camera_input_resolution_requires_zmq_transport(self) -> None:
        cfg = _cfg()
        cfg["cameras"] = {
            "transport": "shared_memory",
            "input_resolution": [480, 640],
        }

        with self.assertRaisesRegex(ValueError, "input_resolution.*retired"):
            self._load(cfg)

    def test_camera_input_resolution_is_rejected_for_sim(self) -> None:
        cfg = _cfg()
        cfg["cameras"]["input_resolution"] = [480, 640]

        with self.assertRaisesRegex(ValueError, "input_resolution.*retired"):
            self._load(cfg)

    def test_viser_block_requires_all_fields_and_distinct_ports(self):
        cfg = _with_viser(_cfg())
        del cfg["viser"]["collision_port"]
        with self.assertRaisesRegex(ValueError, "viser lacks required keys"):
            self._load(cfg)

        cfg = _with_viser(_cfg())
        cfg["viser"]["collision_port"] = cfg["viser"]["policy_port"]
        with self.assertRaisesRegex(ValueError, "deploy config .*: ports must be distinct"):
            self._load(cfg)

        cfg = _with_viser(_cfg())
        cfg["viser"]["port"] = cfg["viser"]["policy_port"]
        with self.assertRaisesRegex(ValueError, "ports must be distinct"):
            self._load(cfg)

        cfg = _with_viser(_cfg())
        cfg["viser"]["policy_port"] = 65536
        with self.assertRaisesRegex(ValueError, "policy_port"):
            self._load(cfg)

    def test_viser_refuses_an_unknown_key(self) -> None:
        cfg = _with_viser(_cfg())
        cfg["viser"]["not_a_viser_key"] = 5591
        with self.assertRaisesRegex(ValueError, "unknown.*not_a_viser_key"):
            self._load(cfg)

    def test_viser_publish_hz_refusal_names_the_value(self) -> None:
        cfg = _with_viser(_cfg())
        cfg["viser"]["publish_hz"] = -2.0
        with self.assertRaisesRegex(
            ValueError, r"viser.publish_hz: Publish rate must be positive, got -2.0"
        ):
            self._load(cfg)

    def test_viser_truth_port_is_an_optional_distinct_stream_port(self) -> None:
        cfg = _with_viser(_cfg())
        cfg["viser"]["truth_port"] = 5591
        self.assertEqual(self._load(cfg)["viser"]["truth_port"], 5591)
        for value, error in (
            (True, "viser.truth_port must be an integer TCP port"),
            (0, "viser.truth_port must be an integer TCP port"),
            (5590, "ports must be distinct.*viser.policy_port.*viser.truth_port"),
            (8080, "ports must be distinct.*viser.port.*viser.truth_port"),
        ):
            with self.subTest(truth_port=value):
                cfg["viser"]["truth_port"] = value
                with self.assertRaisesRegex(ValueError, error):
                    self._load(cfg)

    def test_tactile_port_must_not_overlap_the_viser_truth_port(self) -> None:
        cfg = _with_viser(_tactile_cfg())
        cfg["viser"]["truth_port"] = cfg["tactile"]["port"]
        with self.assertRaisesRegex(
            ValueError, "ports must be distinct.*viser.truth_port.*tactile.port"
        ):
            self._load(cfg)


class TestSupervise(unittest.TestCase):
    """A crashed child must fail the launcher — orchestrators watch the
    exit code, and a silent 0 hides deployment crashes."""

    @staticmethod
    def _sleeper() -> subprocess.Popen:
        # CI runners exec children with SIGINT set to SIG_IGN, which python
        # inherits (it then skips installing the KeyboardInterrupt handler)
        # — restore the default so _teardown's SIGINT ends the sleep
        # promptly instead of stalling into the 20 s kill timeout.
        return subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; "
                "signal.signal(signal.SIGINT, signal.default_int_handler); "
                "time.sleep(60)",
            ]
        )

    def test_crashed_child_propagates_its_code(self):
        crash = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
        sleeper = self._sleeper()
        self.assertEqual(_supervise([("robot", crash), ("sim", sleeper)]), 3)
        self.assertIsNotNone(sleeper.poll())  # survivor torn down

    def test_clean_finisher_exits_zero(self):
        done = subprocess.Popen([sys.executable, "-c", "pass"])
        sleeper = self._sleeper()
        self.assertEqual(_supervise([("robot", done), ("sim", sleeper)]), 0)
        self.assertIsNotNone(sleeper.poll())

    def test_interrupted_children_get_grace_before_second_signal(self):
        exiting = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.1)"])

        _teardown([("sim", exiting)], grace_s=1.0)

        self.assertEqual(exiting.returncode, 0)


if __name__ == "__main__":
    unittest.main()
