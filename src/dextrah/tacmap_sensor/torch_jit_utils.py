# Copyright 2025 Sharpa Group
# Modified by NVIDIA CORPORATION & AFFILIATES for batched quantization and blur.
# Upstream portions: Apache-2.0; see LICENSE and NOTICE.

"""Small TacMap tensor helpers.

Adapted from sharpa-robotics/sharpa-tacmap at commit
e4f8827407e15625368ef0b9cf5a72c44304e16b.
"""

import torch
import torch.nn.functional as F

TACMAP_BLUR_SIGMA = 1.5


def copy_indexed_rows(
    destination: torch.Tensor,
    indices: torch.Tensor,
    source: torch.Tensor,
) -> None:
    """Copy source rows into a destination without advanced-index temporaries."""
    destination.index_copy_(0, indices, source)


@torch.jit.script
def deform_quantize(deform: torch.Tensor) -> torch.Tensor:
    """Quantize TacMap penetration depth in meters to uint8."""
    deform = deform * 1e3
    mask = deform < 0.5
    deform[mask] /= 5e-3
    deform[~mask] = (deform[~mask] - 0.5) / 3e-2 + 100
    deform[deform > 255] = 255
    deform[deform < 0] = 0
    return deform.to(torch.uint8)


def tacmap_blur_kernel(
    resolution_step: int, *, device: torch.device | str
) -> tuple[torch.Tensor, int] | None:
    """Gaussian kernel and padding SharpaTacmap applies after subsampling.

    The kernel spans ~9 taxels of the full-resolution map, so its pixel width
    shrinks with the subsample step and collapses to nothing at coarse steps.
    It is built on ``device`` rather than moved there: CPU and CUDA float32
    exp/division round differently, so a kernel built elsewhere is not
    bitwise the device's own and can flip blurred pixels.

    Args:
        resolution_step: Stride of the taxel-grid subsample
            (``SharpaTacmapCfg.resolution_step``).
        device: Where the kernel is built and applied.

    Returns:
        ``(kernel, padding)`` with ``kernel`` shaped (1, 1, k, k), or None
        when k <= 1 (no blur).
    """
    k = max(1, int(round(9.0 / max(1, int(resolution_step)))))
    if k % 2 == 0:
        k += 1
    if k <= 1:
        return None
    coords = torch.arange(k, device=device, dtype=torch.float32) - (k - 1) / 2
    g = torch.exp(-(coords**2) / (2 * TACMAP_BLUR_SIGMA**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, k, k), k // 2


def tacmap_blur(image: torch.Tensor, kernel: torch.Tensor, padding: int) -> torch.Tensor:
    """Blur (N, H, W) uint8 maps with the sensor kernel and requantize to uint8."""
    x = image.to(dtype=torch.float32).unsqueeze(1)
    y = F.conv2d(x, kernel, padding=padding)
    return y.squeeze(1).round().clamp_(0, 255).to(torch.uint8)
