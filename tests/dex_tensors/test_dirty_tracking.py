"""Dictionary and tensor serialization for the program deployment transport."""

import unittest

import torch


class TestNetworkDictSerialization(unittest.TestCase):
    """Test dict serialization/deserialization for ZeroMQ transport."""

    def test_serialize_deserialize_dict(self):
        """Round-trip dict serialization preserves values."""
        from dex_tensors.network_transport import serialize_dict, deserialize_dict

        original = {
            "proprio": torch.randn(4, 7),
            "hand_pos": torch.randn(4, 3),
            "actions": torch.zeros(4, 12),
        }
        timestamp = 123.456

        data = serialize_dict(original, timestamp)
        result, ts = deserialize_dict(data)

        self.assertAlmostEqual(ts, timestamp, places=3)
        self.assertEqual(set(result.keys()), set(original.keys()))
        for key in original:
            self.assertTrue(torch.allclose(result[key], original[key]), f"Mismatch for key '{key}'")

    def test_serialize_deserialize_tensor_with_marker(self):
        """Tensor serialization with new marker format round-trips."""
        from dex_tensors.network_transport import serialize_tensor, deserialize_tensor

        original = torch.randn(8, 5)
        timestamp = 99.9

        data = serialize_tensor(original, timestamp)
        result, ts = deserialize_tensor(data)

        self.assertAlmostEqual(ts, timestamp, places=3)
        self.assertTrue(torch.allclose(result, original))

    def test_deserialize_message_tensor(self):
        """deserialize_message handles tensor data."""
        from dex_tensors.network_transport import serialize_tensor, deserialize_message

        original = torch.randn(3, 4)
        data = serialize_tensor(original, 1.0)
        result, ts = deserialize_message(data)

        self.assertIsInstance(result, torch.Tensor)
        self.assertTrue(torch.allclose(result, original))

    def test_deserialize_message_dict(self):
        """deserialize_message handles dict data."""
        from dex_tensors.network_transport import serialize_dict, deserialize_message

        original = {"a": torch.ones(3), "b": torch.zeros(5)}
        data = serialize_dict(original, 2.0)
        result, ts = deserialize_message(data)

        self.assertIsInstance(result, dict)
        self.assertTrue(torch.allclose(result["a"], original["a"]))
        self.assertTrue(torch.allclose(result["b"], original["b"]))

    def test_dict_different_dtypes(self):
        """Dict entries with different dtypes serialize correctly."""
        from dex_tensors.network_transport import serialize_dict, deserialize_dict

        original = {
            "float_val": torch.randn(3),
            "int_val": torch.tensor([1, 2, 3], dtype=torch.int32),
            "bool_val": torch.tensor([True, False, True]),
        }
        data = serialize_dict(original, 0.0)
        result, _ = deserialize_dict(data)

        for key in original:
            self.assertEqual(result[key].dtype, original[key].dtype, f"Dtype mismatch for '{key}'")
            self.assertTrue(torch.equal(result[key], original[key]), f"Value mismatch for '{key}'")

    def test_empty_dict(self):
        """Empty dict serialization works."""
        from dex_tensors.network_transport import serialize_dict, deserialize_dict

        data = serialize_dict({}, 0.0)
        result, _ = deserialize_dict(data)
        self.assertEqual(result, {})
