import unittest
from unittest.mock import Mock, call, patch

import torch

from dextrah.fabric.adapter import GlobalFabricAdapter


class TestGlobalFabricAdapterSpeedScales(unittest.TestCase):
    def _make_adapter(self) -> tuple[GlobalFabricAdapter, Mock]:
        adapter = GlobalFabricAdapter.__new__(GlobalFabricAdapter)
        object.__setattr__(adapter, "default_damping_gain", torch.tensor(1.0))
        object.__setattr__(adapter, "default_arm_speed_scale", torch.tensor(0.5))
        object.__setattr__(adapter, "default_hand_speed_scale", torch.tensor(0.75))
        adapter.q = torch.zeros(1, 1)
        adapter.qd = torch.zeros(1, 1)
        adapter._damping_gain = torch.zeros(1)
        fabric = Mock()
        adapter.fabric = fabric
        adapter._arm_speed_scale_taskmaps = ["arm"]
        adapter._hand_speed_scale_taskmaps = ["hand"]
        adapter._current_arm_speed_scale = 1.0
        adapter._current_hand_speed_scale = 1.0
        adapter._arm_part_names = []
        adapter._cspace_part_names = []
        adapter._hand_pca_configs = {}
        adapter._arm_targets = {}
        adapter._hand_targets = {}
        adapter._fabric_action_mode = "cspace_pos"
        adapter._action_mode = "cspace"
        return adapter, fabric

    def test_whole_tick_capture_skips_speed_scale_host_sync(self) -> None:
        adapter, fabric = self._make_adapter()
        damping_gain = torch.tensor(0.5)
        object.__setattr__(adapter, "default_damping_gain", damping_gain)
        adapter.q = torch.zeros(2, 1)
        adapter.qd = torch.zeros(2, 1)
        adapter._damping_gain = torch.zeros(2, 1)
        state = torch.ones(2, 1)

        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            adapter._sync_commands(state, state, [], [])

        fabric.set_speed_scale.assert_not_called()
        self.assertEqual(adapter._current_arm_speed_scale, 1.0)
        self.assertEqual(adapter._current_hand_speed_scale, 1.0)
        self.assertTrue(torch.equal(adapter.q, state))
        self.assertTrue(torch.equal(adapter.qd, state))
        self.assertTrue(torch.equal(adapter._damping_gain, torch.full((2, 1), 0.5)))

    def test_eager_tick_updates_speed_scales(self) -> None:
        adapter, fabric = self._make_adapter()
        object.__setattr__(adapter, "default_damping_gain", 1.25)

        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            adapter._sync_commands(torch.ones(1, 1), torch.ones(1, 1), [], [])

        self.assertEqual(
            fabric.set_speed_scale.call_args_list,
            [
                call(0.5, ["arm"]),
                call(0.75, ["hand"]),
            ],
        )
        self.assertEqual(adapter._current_arm_speed_scale, 0.5)
        self.assertEqual(adapter._current_hand_speed_scale, 0.75)
        self.assertTrue(torch.equal(adapter._damping_gain, torch.tensor([1.25])))

    def test_per_env_vector_pushes_every_eager_tick_without_validation(self) -> None:
        adapter, fabric = self._make_adapter()
        object.__setattr__(adapter, "default_damping_gain", 1.0)
        arm = torch.tensor([0.3, 0.7, 1.0])
        object.__setattr__(adapter, "default_arm_speed_scale", arm)
        adapter.q = torch.zeros(3, 1)
        adapter.qd = torch.zeros(3, 1)
        adapter._damping_gain = torch.zeros(3, 1)
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            adapter._sync_commands(torch.ones(3, 1), torch.ones(3, 1), [], [])
            adapter._sync_commands(torch.ones(3, 1), torch.ones(3, 1), [], [])
        arm_calls = [c for c in fabric.set_speed_scale.call_args_list if c.args[1] == ["arm"]]
        self.assertEqual(len(arm_calls), 2)  # vectors are re-pushed each tick
        for c in arm_calls:
            self.assertTrue(torch.equal(c.args[0], arm))
            self.assertEqual(c.kwargs, {"validate": False})
        self.assertIsNone(adapter._current_arm_speed_scale)  # no scalar dedupe key
        hand_calls = [c for c in fabric.set_speed_scale.call_args_list if c.args[1] == ["hand"]]
        self.assertEqual(hand_calls, [call(0.75, ["hand"])])  # scalar path: deduped, validated

    def test_per_env_vector_rejects_bad_shape_and_has_no_fallback(self) -> None:
        adapter, fabric = self._make_adapter()
        object.__setattr__(adapter, "default_damping_gain", 1.0)
        adapter.q = torch.zeros(2, 1)
        adapter.qd = torch.zeros(2, 1)
        adapter._damping_gain = torch.zeros(2, 1)
        object.__setattr__(adapter, "default_arm_speed_scale", torch.ones(2, 2))
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            with self.assertRaises(ValueError):
                adapter._sync_commands(torch.ones(2, 1), torch.ones(2, 1), [], [])
        object.__setattr__(adapter, "default_arm_speed_scale", torch.tensor([0.4, 0.9]))
        fabric.set_speed_scale.side_effect = TypeError("unexpected keyword argument 'validate'")
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            with self.assertRaises(TypeError):  # an old fabrics-sim pin fails loud
                adapter._sync_commands(torch.ones(2, 1), torch.ones(2, 1), [], [])

    def test_one_env_vector_takes_the_scalar_path(self) -> None:
        adapter, fabric = self._make_adapter()
        object.__setattr__(adapter, "default_damping_gain", 1.0)
        adapter.q = torch.zeros(1, 1)
        adapter.qd = torch.zeros(1, 1)
        adapter._damping_gain = torch.zeros(1, 1)
        object.__setattr__(adapter, "default_arm_speed_scale", torch.tensor([0.7]))
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            adapter._sync_commands(torch.ones(1, 1), torch.ones(1, 1), [], [])
            adapter._sync_commands(torch.ones(1, 1), torch.ones(1, 1), [], [])
        arm_calls = [c for c in fabric.set_speed_scale.call_args_list if c.args[1] == ["arm"]]
        self.assertEqual(len(arm_calls), 1)  # deduped scalar, no validate kwarg
        self.assertAlmostEqual(arm_calls[0].args[0], 0.7, places=6)
        self.assertEqual(arm_calls[0].kwargs, {})


if __name__ == "__main__":
    unittest.main()
