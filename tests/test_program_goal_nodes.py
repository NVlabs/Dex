"""Per-env masking of the shared success metric."""

import pytest
import torch
from dex_tensors.engine import build, external


class TestSuccessMetricMask:
    """SuccessMetricNode uses the masked mean, or the population mean for an empty mask."""

    def _graph(self, n=8):
        from dextrah.tasks.nodes.episode import SuccessMetricNodeCfg

        class Info:
            num_envs = n
            device = "cpu"

        with build("g", info=Info()) as g:
            hit = external("hit", shape=(n,), dtype=torch.bool)
            mask = external("mask", shape=(n,), dtype=torch.bool)
            metric = SuccessMetricNodeCfg().make(in_region=hit, mask=mask)
        return g, metric, hit, mask

    def test_masked_mean_and_population_fallback(self):
        g, metric, hit, mask = self._graph()
        hit.set(torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool))
        mask.set(torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.bool))
        metric.step()
        assert metric.mean_success.item() == pytest.approx(0.0)
        mask.set(torch.tensor([1, 1, 0, 0, 0, 0, 1, 0], dtype=torch.bool))
        metric.step()
        assert metric.mean_success.item() == pytest.approx(2.0 / 3.0)
        mask.set(torch.zeros(8, dtype=torch.bool))
        metric.step()
        assert metric.mean_success.item() == pytest.approx(0.5)
