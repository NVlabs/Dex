"""TacMap blur kernel normalization, symmetry, support and device selection."""

import unittest

import torch

from dextrah.tacmap_sensor.torch_jit_utils import tacmap_blur, tacmap_blur_kernel


class TestTacmapBlur(unittest.TestCase):
    def test_sensor_blur_kernel(self) -> None:
        kernel, padding = tacmap_blur_kernel(4, device="cpu")
        self.assertEqual(tuple(kernel.shape), (1, 1, 3, 3))
        self.assertEqual(padding, 1)
        self.assertAlmostEqual(float(kernel.sum()), 1.0, delta=1e-6)
        torch.testing.assert_close(kernel, kernel.flip(-1))
        torch.testing.assert_close(kernel, kernel.flip(-2))
        torch.testing.assert_close(kernel, kernel.transpose(-1, -2))
        self.assertAlmostEqual(float(kernel[0, 0, 1, 1]), 0.1478, places=3)
        self.assertEqual(tuple(tacmap_blur_kernel(2, device="cpu")[0].shape), (1, 1, 5, 5))
        self.assertIsNone(tacmap_blur_kernel(9, device="cpu"))
        # Built on the requested device, not moved there: the sensor's kernel
        # must be the one its own device computes.
        self.assertEqual(tacmap_blur_kernel(4, device="meta")[0].device.type, "meta")

        spike = torch.zeros((5, 60, 60), dtype=torch.uint8)
        spike[0, 25, 25] = 255
        out = tacmap_blur(spike, kernel, padding)
        self.assertTrue(bool((out[0, 24:27, 24:27] > 0).all()))
        self.assertEqual(int((out > 0).sum()), 9)
