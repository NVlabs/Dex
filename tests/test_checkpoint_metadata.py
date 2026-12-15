"""Unit tests for the CheckpointMetadata sidecar."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import dataclass

import torch

from dextrah.deployment.checkpoint_metadata import (
    CheckpointMetadata,
    load_alongside,
    sidecar_adr_increments,
    sidecar_path,
)
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs, observation_catalog


class TestSidecarPath(unittest.TestCase):
    def test_pth_extension_stripped(self):
        self.assertEqual(
            sidecar_path("/runs/abc/last_dextrah_ep_5000.pth"),
            "/runs/abc/last_dextrah_ep_5000_meta.pkl",
        )

    def test_no_extension(self):
        self.assertEqual(
            sidecar_path("/runs/abc/best"),
            "/runs/abc/best_meta.pkl",
        )

    def test_unusual_extension_stripped(self):
        self.assertEqual(
            sidecar_path("/runs/abc/model.bin"),
            "/runs/abc/model_meta.pkl",
        )


class TestCheckpointMetadata(unittest.TestCase):
    def test_observation_catalog_roundtrip(self) -> None:
        record = RoleObs(policy=ObsLayout("label", (ObsPart("x", 2),))).contract(
            {"policy": {"x": torch.zeros(3, 2)}}, action_dim=1, basis={}
        )
        catalog = observation_catalog(record)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "ckpt_meta.pkl")
            CheckpointMetadata(obs_contract=catalog).save(path)
            self.assertEqual(CheckpointMetadata.load(path).obs_contract, catalog)

    def test_old_pickle_does_not_acquire_a_contract(self) -> None:
        meta = CheckpointMetadata()
        vars(meta)["obs_layouts"] = {"policy": "label"}
        del meta.obs_contract
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "old_meta.pkl")
            meta.save(path)
            loaded = CheckpointMetadata.load(path)
            self.assertIsNone(loaded.obs_contract)

    def test_default_fields_are_none(self):
        meta = CheckpointMetadata()
        self.assertIsNone(meta.adr_level)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "ckpt_meta.pkl")
            CheckpointMetadata(adr_level=37.0).save(path)
            loaded = CheckpointMetadata.load(path)
            self.assertEqual(loaded.adr_level, 37.0)

    def test_save_load_none_adr(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "ckpt_meta.pkl")
            CheckpointMetadata().save(path)
            loaded = CheckpointMetadata.load(path)
            self.assertIsNone(loaded.adr_level)


class TestLoadAlongside(unittest.TestCase):
    def test_returns_none_when_missing(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "model.pth")
            self.assertIsNone(load_alongside(ckpt))

    def test_returns_metadata_when_present(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "model.pth")
            CheckpointMetadata(adr_level=42.0).save(sidecar_path(ckpt))
            loaded = load_alongside(ckpt)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.adr_level, 42.0)


class TestSidecarAdrIncrements(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "model_meta.pkl")

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, adr_level: float | None) -> None:
        CheckpointMetadata(adr_level=adr_level).save(self.path)

    def read(self) -> int:
        return sidecar_adr_increments(self.path, "the caller needs it")

    def test_integral_level(self):
        self.write(19.0)
        self.assertEqual(self.read(), 19)

    def test_float_mean_within_tolerance_is_its_integer(self):
        # from_program records the mean of the per-env counts
        self.write(24.9999999)
        self.assertEqual(self.read(), 25)

    def test_missing_sidecar_raises(self):
        with self.assertRaisesRegex(
            FileNotFoundError,
            "no CheckpointMetadata sidecar at .*model_meta.pkl: the caller needs it$",
        ):
            self.read()

    def test_missing_adr_level_raises(self):
        self.write(None)
        with self.assertRaisesRegex(
            ValueError, "model_meta.pkl carries no adr_level: the caller needs it$"
        ):
            self.read()

    def test_non_finite_level_raises(self):
        for level in (float("nan"), float("inf")):
            self.write(level)
            with (
                self.subTest(level=level),
                self.assertRaisesRegex(
                    ValueError,
                    "model_meta.pkl adr_level=.* is not an ADR increment count: the caller needs it$",
                ),
            ):
                self.read()

    def test_non_integral_level_raises(self):
        self.write(18.5)
        with self.assertRaisesRegex(
            ValueError,
            "model_meta.pkl adr_level=18.5 is not an ADR increment count: the caller needs it$",
        ):
            self.read()


if __name__ == "__main__":
    unittest.main()


class TestFromProgram(unittest.TestCase):
    """from_program snapshots raw buffers through Program.buffer()."""

    def _program_with_plan(self):
        import torch
        from dex_tensors.engine import Node, NodeCfg, OutTensor, build, external

        from dextrah.program.deploy import Frozen, Process

        class AdrStubNode(Node):
            def __init__(self, cfg, *, u):
                self.u = u
                self.adr_num_increments = OutTensor()

            def compute(self):
                self.adr_num_increments = self.u * 1.0

        @dataclass(kw_only=True)
        class AdrStubCfg(NodeCfg):
            class_type = AdrStubNode

        with build("meta") as g:
            u = external("u", shape=(2,))
            adr = AdrStubCfg().make(u=u)
            # handle refs exist only inside the build block, exactly as
            # the real tasks declare their plans
            plan = [
                Process(
                    "fabric",
                    inputs={"damping": Frozen(adr.adr_num_increments)},
                    outputs={"level": adr.adr_num_increments},
                )
            ]

        def get_observations():
            return adr.adr_num_increments

        program = g.program(get_observations=get_observations)
        program.setup()
        u.set(torch.full((2,), 3.0))
        program.get_observations()
        program.deployment_plan = plan
        return program

    def test_snapshot_holds_last_computed_values(self):
        meta = CheckpointMetadata.from_program(self._program_with_plan(), task="meta-test")
        self.assertEqual(meta.adr_level, 3.0)
        self.assertIn("adr.adr_num_increments", meta.frozen_ports)
        # canonicalized to a single-env row of the trained-against value
        self.assertEqual(meta.frozen_ports["adr.adr_num_increments"].tolist(), [3.0])
        self.assertTrue(meta.plan_digest)


class TestFrozenPortLifecycle(unittest.TestCase):
    """Training-start fail-fast vs save-time record: a frozen port that
    cannot resolve must kill the run AT EXPORT (shared deploy.py path —
    the dex_rl entrypoint exports before step one),
    while a save-time-only failure is recorded in the sidecar so deploy
    attributes the true cause instead of 'STALE SIDECAR'."""

    def _program_with_orphan_frozen(self):
        import torch
        from dex_tensors.engine import Node, NodeCfg, OutTensor, build, external

        from dextrah.program.deploy import Frozen, Process

        class PassNode(Node):
            def __init__(self, cfg, *, u):
                self.u = u
                self.out = OutTensor()

            def compute(self):
                self.out = self.u * 1.0

        @dataclass(kw_only=True)
        class PassCfg(NodeCfg):
            class_type = PassNode

        with build("meta_orphan") as g:
            u = external("u", shape=(2,))
            live = PassCfg().make(u=u, name="live")
            # no entry reads orphan.out — its buffer never materializes
            orphan = PassCfg().make(u=u, name="orphan")
            plan = [
                Process(
                    "fabric",
                    inputs={"u": u, "cal": Frozen(orphan.out)},
                    outputs={"level": live.out},
                )
            ]
        del orphan

        def get_observations():
            return live.out

        program = g.program(get_observations=get_observations)
        u.set(torch.full((2,), 3.0))
        program.setup()
        program.deployment_plan = plan
        return program, g, plan

    def test_export_raises_on_unresolvable_frozen_port(self):
        from dextrah.program.deploy import export_deployment_plan, validate_deployment

        program, g, plan = self._program_with_orphan_frozen()
        regions = validate_deployment(g, plan)
        with self.assertRaisesRegex(
            RuntimeError,
            r"frozen port 'cal'.*orphan\.out.*"
            r"unresolvable at plan export",
        ):
            export_deployment_plan(g, program, plan, regions)

    def test_save_records_error_and_roundtrips(self):
        program, _g, _plan = self._program_with_orphan_frozen()
        meta = CheckpointMetadata.from_program(program, task="meta-test")
        # never kills the save; the reason rides the sidecar
        self.assertNotIn("orphan.out", meta.frozen_ports or {})
        self.assertIn("orphan.out", meta.frozen_ports_errors)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m_meta.pkl")
            meta.save(path)
            loaded = CheckpointMetadata.load(path)
        self.assertEqual(loaded.frozen_ports_errors, meta.frozen_ports_errors)
