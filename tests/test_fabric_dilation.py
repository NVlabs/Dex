"""Fabric adapter dilation caps remain scaled across ADR updates."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from dextrah.fabric import adapter as adapter_module


@pytest.fixture
def adapter_factory(monkeypatch):
    from fabrics_sim.fabric_terms.attractor import Attractor
    from fabrics_sim.fabrics.global_fabric import GlobalFabric

    class SyntheticFabric:
        # Exercise upstream rescaling and ADR APIs, including their actual terms.
        rescale_velocity_max = GlobalFabric.rescale_velocity_max
        set_speed_scale = GlobalFabric.set_speed_scale
        speed_controlled_taskmaps = GlobalFabric.speed_controlled_taskmaps

        def __init__(self, *args, **kwargs):
            self.batch_size = 2
            self.num_joints = 23
            self.arm_parts = [{"name": "arm", "joint_indices": list(range(7))}]
            self.cspace_parts = [
                {"name": "hand", "type": "hand", "joint_indices": list(range(7, 23))}
            ]
            self.default_config = torch.zeros(2, 23)
            self.force = 0.0
            self.evaluation_dts = []
            self.evaluation_positions = []
            self.taskmap_containers = {}
            self.terms = {}
            for name in ("arm_cspace", "hand_cspace"):
                term = Attractor(
                    True,
                    {
                        "min_isotropic_mass": 1.0,
                        "speed_control": True,
                        "velocity_max": 4.0,
                        "speed_scale": 1.0,
                    },
                    "cpu",
                    False,
                )
                self.terms[name] = term
                self.taskmap_containers[name] = SimpleNamespace(
                    fabric_terms=lambda term=term: [term]
                )

        def set_action_mode(self, mode):
            pass

        def create_sphere_repulsion_weights(self):
            return None

        def set_features(self, *args, **kwargs):
            pass

        def __call__(self, q, qd, dt):
            self.evaluation_dts.append(dt)
            self.evaluation_positions.append(q.clone())
            eye = torch.eye(23).expand(2, -1, -1)
            return eye, torch.full_like(q, self.force), eye

    world = Mock()
    world.get_object_ids.return_value = (None, None, None, None)
    monkeypatch.setattr("fabrics_sim.utils.utils.initialize_warp", lambda *args: None)
    monkeypatch.setattr(
        "fabrics_sim.worlds.world_mesh_model.WorldMeshesModel", lambda **kwargs: world
    )
    monkeypatch.setattr("fabrics_sim.fabrics.global_fabric.GlobalFabric", SyntheticFabric)

    class TorchProxy(SimpleNamespace):
        def __getattr__(self, name):
            return getattr(torch, name)

    monkeypatch.setattr(
        adapter_module,
        "torch",
        TorchProxy(
            device=torch.device,
            zeros=lambda *shape, device: torch.zeros(*shape),
            ones=lambda *shape, device: torch.ones(*shape),
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def make(k, steps, dt):
        adapter = adapter_module.GlobalFabricAdapter(
            "kuka_allegro",
            2,
            "cspace",
            dt,
            decimation=steps,
            time_dilation=k,
            eager=True,
        )
        adapter.default_damping_gain = 1.0
        adapter.default_arm_speed_scale = 1.0
        adapter.default_hand_speed_scale = 1.0
        return adapter

    return make


@pytest.mark.parametrize("k", [0.5, 1.5, 2.0])
@pytest.mark.parametrize("steps", [1, 2, 8])
def test_constructor_caps_follow_dilation_and_survive_adr(adapter_factory, k, steps):
    adapter = adapter_factory(k, steps, 1 / 240)
    for term in adapter.fabric.terms.values():
        assert term._pending_decimation_scale == pytest.approx(1 / k)
        term._build_speed_limit(1, 2)
        torch.testing.assert_close(term.effective_velocity_max, torch.full((2, 1), 4.0 / k))
    for arm_scale, hand_scale in [(0.3, 0.7), (0.5, 1.0), (0.3, 0.7)]:
        adapter.default_arm_speed_scale = arm_scale
        adapter.default_hand_speed_scale = hand_scale
        adapter._sync_commands(
            torch.zeros(2, 23), torch.zeros(2, 23), [torch.zeros(2, 7)], [torch.zeros(2, 16)]
        )
        for name, scale in [("arm_cspace", arm_scale), ("hand_cspace", hand_scale)]:
            term = adapter.fabric.terms[name]
            assert term._pending_decimation_scale == pytest.approx(1 / k)
            torch.testing.assert_close(
                term.effective_velocity_max, torch.full((2, 1), 4.0 * scale / k)
            )
