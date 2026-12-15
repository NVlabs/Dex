"""CPU checks for primitive keypoint offsets and contact-sensor refresh math.

Injected sensors exercise the node math without Isaac Lab sensor plumbing.
"""

from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import build

from dextrah.nodes.keypoint import box_corner_offsets
from dextrah.nodes.scene.contact_sensor import ContactSensorSourceNode, ContactSensorSourceNodeCfg
from dextrah.nodes.scene.object_geometry import bbox_keypoint_offsets
from dextrah.physics.backend import PhysicsBackend

N = 4


class Info:
    num_envs = N
    device = "cpu"


class TestKeypointOffsets:
    def test_cube_matches_corner_order(self):
        got = bbox_keypoint_offsets(0.15, N, "cpu")
        expected = box_corner_offsets((0.15, 0.15, 0.15)).unsqueeze(0).expand(N, 8, 3)
        assert torch.allclose(got, expected)


def _fake_sensor(force_matrix: torch.Tensor):
    """(N, B, M, 3) filtered force matrix exposed through its `.torch` attribute."""
    array = SimpleNamespace(torch=force_matrix)
    return SimpleNamespace(data=SimpleNamespace(force_matrix_w=array, normal_force_matrix_w=array))


class TestContactRefresh:
    def _node(
        self, *, backend: PhysicsBackend = PhysicsBackend.PHYSX, **cfg_kw
    ) -> ContactSensorSourceNode:
        env = SimpleNamespace(num_envs=N, device="cpu", physics_backend=backend)
        cfg = ContactSensorSourceNodeCfg(
            finger_bodies={"index": "index_tip", "thumb": "thumb_tip"}, **cfg_kw
        )
        with build("g", info=Info()):
            node = cfg.make(env)
        return node

    @pytest.mark.parametrize("backend", list(PhysicsBackend))
    def test_scene_readers_preserve_backend_force_semantics(self, backend: PhysicsBackend) -> None:
        node = self._node(backend=backend, target_object_contact_path="/World/target")
        sensor = _fake_sensor(torch.tensor([0.0, 0.0, 3.0]).repeat(N, 1, 1, 1))
        sensor.data.force_matrix_w = SimpleNamespace(
            torch=torch.tensor([4.0, 0.0, 3.0]).repeat(N, 1, 1, 1)
        )
        node._finger_sensors = {"index": [sensor], "thumb": [sensor]}
        node._target_sensors = [sensor]
        node._target_sensor_force_sign = -1.0
        node._receptacle_sensors = []
        node.refresh()
        expected = torch.tensor(
            [0.0, 0.0, 3.0] if backend == PhysicsBackend.PHYSX else [4.0, 0.0, 3.0]
        )
        torch.testing.assert_close(node.contact_force_index, expected.repeat(N, 1))
        torch.testing.assert_close(node.object_target_contact_force, -expected.repeat(N, 1))

    def test_requires_finger_bodies(self):
        env = SimpleNamespace(num_envs=N, device="cpu", physics_backend=PhysicsBackend.PHYSX)
        with build("g", info=Info()):
            with pytest.raises(Exception):
                ContactSensorSourceNodeCfg().make(env)

    def test_finger_forces_and_contact_count(self):
        node = self._node(contact_force_threshold=0.5)
        f_index = torch.zeros(N, 1, 1, 3)
        f_index[0] = torch.tensor([1.0, 0.0, 0.0])  # above threshold
        f_index[1] = torch.tensor([0.2, 0.0, 0.0])  # below
        f_thumb = torch.zeros(N, 2, 1, 3)  # two bodies, summed
        f_thumb[0, 0] = torch.tensor([0.0, 0.4, 0.0])
        f_thumb[0, 1] = torch.tensor([0.0, 0.4, 0.0])
        node._finger_sensors = {
            "index": [_fake_sensor(f_index)],
            "thumb": [_fake_sensor(f_thumb)],
        }
        node._target_sensors = []
        node._receptacle_sensors = []
        node.refresh()
        assert torch.allclose(node.contact_force_index[0], torch.tensor([1.0, 0.0, 0.0]))
        assert torch.allclose(node.contact_force_thumb[0], torch.tensor([0.0, 0.8, 0.0]))
        expected_mag = torch.zeros(N, 2)
        expected_mag[0] = torch.tensor([1.0, 0.8])
        expected_mag[1, 0] = 0.2
        assert torch.allclose(node.fingertip_contact_forces, expected_mag)
        # env 0: both fingers above 0.5; env 1: none
        assert node.num_fingers_in_contact[0].item() == 2.0
        assert node.num_fingers_in_contact[1].item() == 0.0
        assert node.num_fingers_in_contact_obs.shape == (N, 1)

    def test_target_force_negated(self):
        node = self._node(target_object_contact_path="/World/target")
        node._finger_sensors = {
            "index": [_fake_sensor(torch.zeros(N, 1, 1, 3))],
            "thumb": [_fake_sensor(torch.zeros(N, 1, 1, 3))],
        }
        node._target_sensor_force_sign = -1.0
        t = torch.zeros(N, 1, 1, 3)
        t[2] = torch.tensor([0.0, 0.0, 3.0])
        node._target_sensors = [_fake_sensor(t)]
        node._receptacle_sensors = []
        node.refresh()
        # measured on the target, reported as force-on-object (negated)
        assert torch.allclose(node.object_target_contact_force[2], torch.tensor([0.0, 0.0, -3.0]))
        assert node.object_target_contact_scalar[2].item() == pytest.approx(3.0)
        assert node.object_target_contact_force_all.shape == (N, 1, 3)

    def test_target_force_reads_the_destination_instance(self):
        """Two fixture instances: each env's penalty force is the contact
        with ITS destination instance (bug C1: instance 0 was read for
        every env, so an extraction spawn paid for resting in its source
        and an insertion into instance 1 went unpenalized)."""
        dest = torch.tensor([0, 1, 1, 0])[:N]
        env = SimpleNamespace(num_envs=N, device="cpu", physics_backend=PhysicsBackend.PHYSX)
        cfg = ContactSensorSourceNodeCfg(
            finger_bodies={"index": "index_tip", "thumb": "thumb_tip"},
            target_object_contact_paths=["/World/fixture", "/World/fixture_1"],
        )
        with build("g", info=Info()):
            node = cfg.make(env, target_instance=dest)
        node._finger_sensors = {
            "index": [_fake_sensor(torch.zeros(N, 1, 1, 3))],
            "thumb": [_fake_sensor(torch.zeros(N, 1, 1, 3))],
        }
        node._target_sensor_force_sign = -1.0
        f0 = torch.zeros(N, 1, 1, 3)
        f1 = torch.zeros(N, 1, 1, 3)
        f0[0] = torch.tensor([0.0, 0.0, 1.0])  # env 0 touches instance 0 (its dest)
        f0[1] = torch.tensor([0.0, 0.0, 5.0])  # env 1 rests in instance 0 (its SOURCE)
        f1[1] = torch.tensor([0.0, 2.0, 0.0])  # env 1 touches instance 1 (its dest)
        f1[2] = torch.tensor([0.0, 0.0, 7.0])  # env 2 slams instance 1 (its dest)
        node._target_sensors = [_fake_sensor(f0), _fake_sensor(f1)]
        node._receptacle_sensors = []
        node.refresh()
        assert node.object_target_contact_force_all.shape == (N, 2, 3)
        assert torch.allclose(node.object_target_contact_force[0], torch.tensor([0.0, 0.0, -1.0]))
        assert torch.allclose(node.object_target_contact_force[1], torch.tensor([0.0, -2.0, 0.0]))
        assert node.object_target_contact_scalar[1].item() == pytest.approx(2.0)  # not 5
        assert node.object_target_contact_scalar[2].item() == pytest.approx(7.0)  # not 0
        assert node.object_target_contact_scalar[3].item() == pytest.approx(0.0)
        # every instance's force stays available for diagnostics
        assert torch.allclose(
            node.object_target_contact_force_all[1, 0], torch.tensor([0.0, 0.0, -5.0])
        )

    def test_target_paths_cfg_is_validated(self):
        env = SimpleNamespace(num_envs=N, device="cpu", physics_backend=PhysicsBackend.PHYSX)
        fingers = {"index": "index_tip", "thumb": "thumb_tip"}
        with build("g", info=Info()):
            with pytest.raises(ValueError, match="not both"):
                ContactSensorSourceNodeCfg(
                    finger_bodies=fingers,
                    target_object_contact_path="/World/fixture",
                    target_object_contact_paths=["/World/fixture"],
                ).make(env)
            with pytest.raises(ValueError, match="target_instance input"):
                ContactSensorSourceNodeCfg(
                    finger_bodies=fingers,
                    target_object_contact_paths=["/World/fixture", "/World/fixture_1"],
                ).make(env)
            with pytest.raises(ValueError, match="only meaningful"):
                ContactSensorSourceNodeCfg(
                    finger_bodies=fingers,
                    target_object_contact_path="/World/fixture",
                ).make(env, target_instance=torch.zeros(N, dtype=torch.long))

    def test_receptacle_magnitudes_do_not_cancel(self):
        node = self._node(compute_receptacle_unwanted_contact=True)
        node._finger_sensors = {
            "index": [_fake_sensor(torch.zeros(N, 1, 1, 3))],
            "thumb": [_fake_sensor(torch.zeros(N, 1, 1, 3))],
        }
        node._target_sensors = []
        r = torch.zeros(N, 1, 2, 3)  # two opposing contacts
        r[0, 0, 0] = torch.tensor([2.0, 0.0, 0.0])
        r[0, 0, 1] = torch.tensor([-2.0, 0.0, 0.0])
        node._receptacle_sensors = [_fake_sensor(r)]
        node.refresh()
        # net vector cancels; the scalar (sum of magnitudes) must not
        assert torch.allclose(node.receptacle_unwanted_contact_force[0], torch.zeros(3))
        assert node.receptacle_unwanted_contact_scalar[0].item() == (pytest.approx(4.0))

    def test_missing_force_matrix_raises(self):
        node = self._node()
        bad = SimpleNamespace(data=SimpleNamespace(normal_force_matrix_w=None))
        node._finger_sensors = {"index": [bad], "thumb": [bad]}
        node._target_sensors = []
        node._receptacle_sensors = []
        with pytest.raises(RuntimeError, match="no filtered force matrix"):
            node.refresh()

    def test_reset_zeroes_the_reset_rows_of_every_force_output(self):
        """A reset env has no contact until its next physics tick (Isaac Lab
        zeroes its sensors on reset); the copies this node publishes must
        not carry the ended episode's forces into the first observation of
        the new one, while every other env keeps its live values."""
        node = self._node(
            target_object_contact_path="/World/target", compute_receptacle_unwanted_contact=True
        )
        f = torch.ones(N, 1, 1, 3)
        node._finger_sensors = {
            "index": [_fake_sensor(f)],
            "thumb": [_fake_sensor(2.0 * f)],
        }
        node._target_sensor_force_sign = -1.0
        node._target_sensors = [_fake_sensor(3.0 * f)]
        node._receptacle_sensors = [_fake_sensor(4.0 * f)]
        node.refresh()
        outputs = (
            "fingertip_contact_forces",
            "num_fingers_in_contact",
            "num_fingers_in_contact_obs",
            "contact_force_index",
            "contact_force_thumb",
            "object_target_contact_scalar",
            "object_target_contact_force",
            "object_target_contact_force_all",
            "receptacle_unwanted_contact_force",
            "receptacle_unwanted_contact_scalar",
            "receptacle_unwanted_contact_obs",
        )
        before = {name: getattr(node, name).clone() for name in outputs}
        assert all((before[name] != 0).all() for name in outputs)
        reset_ids = torch.tensor([0, 2])
        kept = torch.ones(N, dtype=torch.bool)
        kept[reset_ids] = False
        node.reset(reset_ids)
        for name in outputs:
            after = getattr(node, name)
            assert (after[reset_ids] == 0).all(), name
            assert torch.equal(after[kept], before[name][kept]), name


def _live_sensor(prim_path: str, filter_paths=None):
    """A host-owned sensor handle as bind_scene sees it: cfg carries the
    creation-time prim path and filter."""
    return SimpleNamespace(
        cfg=SimpleNamespace(prim_path=prim_path, filter_prim_paths_expr=list(filter_paths or []))
    )


class TestBindSceneAdopt:
    """The swap path: bind_scene re-acquires host-owned sensors by their
    deterministic registry names and verifies each was created for the
    same prim path + filter this cfg would author; adopt seeds buffers
    without touching sim (contact sensors self-zero)."""

    OBJ = "/World/envs/env_.*/object/.*"

    def _env_with_stage(self, cfg):
        """A fake env whose scene.sensors dict matches what setup_scene
        would have registered for `cfg`."""
        sensors = {}
        for finger, body in cfg.finger_bodies.items():
            sensors[f"contact_{finger}_0"] = _live_sensor(
                f"/World/envs/env_.*/{cfg.robot_prim_name}/{body}",
                [cfg.manipulated_object_contact_path],
            )
        if cfg.create_manipulated_object_sensor:
            sensors["contact_object"] = _live_sensor(cfg.manipulated_object_contact_path)
        if cfg.target_object_contact_path:
            sensors["contact_target"] = _live_sensor(
                cfg.target_object_contact_path, [cfg.manipulated_object_contact_path]
            )
            sensors["contact_receptacle_unwanted_0"] = _live_sensor(
                cfg.target_object_contact_path,
                [cfg.robot_contact_filter_path, cfg.manipulated_object_contact_path],
            )
        return SimpleNamespace(
            num_envs=N,
            device="cpu",
            physics_backend=PhysicsBackend.PHYSX,
            scene=SimpleNamespace(sensors=sensors),
        )

    def _make(self, **cfg_kw):
        cfg = ContactSensorSourceNodeCfg(
            finger_bodies={"index": "index_tip", "thumb": "thumb_tip"}, **cfg_kw
        )
        env = self._env_with_stage(cfg)
        with build("g", info=Info()):
            node = cfg.make(env)
        return node, env

    def test_bind_reacquires_all_sensors(self):
        node, env = self._make(
            target_object_contact_path="/World/envs/env_.*/target",
            compute_receptacle_unwanted_contact=True,
        )
        node.bind_scene()
        assert node._finger_sensors["index"][0] is (env.scene.sensors["contact_index_0"])
        assert node._finger_sensors["thumb"][0] is (env.scene.sensors["contact_thumb_0"])
        assert node._object_sensor is env.scene.sensors["contact_object"]
        assert node._target_sensors == [env.scene.sensors["contact_target"]]
        assert node._target_sensor_force_sign == -1.0
        assert node._receptacle_sensors == [env.scene.sensors["contact_receptacle_unwanted_0"]]

    def test_bind_without_optional_sensors(self):
        node, env = self._make()
        node.bind_scene()
        assert node._target_sensors == []
        assert node._receptacle_sensors == []

    def test_bind_missing_sensor_rejects(self):
        node, env = self._make()
        del env.scene.sensors["contact_thumb_0"]
        with pytest.raises(RuntimeError, match="not in live"):
            node.bind_scene()

    def test_bind_filter_mismatch_rejects(self):
        node, env = self._make()
        env.scene.sensors["contact_index_0"] = _live_sensor(
            "/World/envs/env_.*/Robot/index_tip", ["/World/envs/env_.*/OTHER_object/.*"]
        )
        with pytest.raises(RuntimeError, match="does not satisfy"):
            node.bind_scene()

    def test_adopt_seeds_buffers_without_sim(self):
        node, env = self._make()
        node.bind_scene()
        node.adopt()
        assert node._setup_done
        assert node.fingertip_contact_forces.shape == (N, 2)
        assert node.num_fingers_in_contact_obs.shape == (N, 1)
        node.adopt()  # idempotent


def test_all_scene_nodes_swap_capable():
    """CONTRACT: every scene node (has setup_scene) in nodes/scene/ must
    implement bind_scene() AND adopt() — the engine's swap gate refuses
    the whole graph otherwise (one node without them blocks every live
    behavior swap)."""
    import importlib
    import inspect
    import pkgutil

    from dextrah.nodes import scene

    checked, missing = [], []
    for leaf in pkgutil.iter_modules(scene.__path__):
        module = importlib.import_module(f"{scene.__name__}.{leaf.name}")
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module.__name__:
                continue
            if not hasattr(cls, "setup_scene"):
                continue
            checked.append(name)
            for hook in ("bind_scene", "adopt"):
                if not callable(getattr(cls, hook, None)):
                    missing.append(f"{name}.{hook}")
    assert checked, "no scene node found under dextrah.nodes.scene"
    assert not missing, (
        f"scene nodes missing swap hooks (graphs containing them cannot "
        f"swap onto a live stage): {missing}"
    )
