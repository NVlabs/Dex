"""The packer enforcing a declared layout (names + order at build, widths at first read)."""

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.program.obs_layout import ObsPart
from dextrah.tasks.observations.packing import ObsPackerNodeCfg

N = 4


PARTS = (ObsPart("a", 2), ObsPart("b", 1), ObsPart("c", 3))


def _pack(parts, **shapes):
    with build("g"):
        exts = {k: external(k, shape=(N,) + tuple(v)) for k, v in shapes.items()}
        node = ObsPackerNodeCfg(parts=parts).make(**exts)
    return node, exts


class TestPackerContract:
    def test_matching_pack_reads(self):
        node, ext = _pack(PARTS, a=(2,), b=(), c=(3,))
        ext["a"].set(torch.ones(N, 2))
        ext["b"].set(torch.ones(N))
        ext["c"].set(torch.ones(N, 3))
        assert node.out.shape == (N, 6)

    def test_free_form_pack_still_accepts_anything(self):
        node, ext = _pack(None, z=(7,), y=(1,))
        ext["z"].set(torch.zeros(N, 7))
        ext["y"].set(torch.zeros(N, 1))
        assert node.out.shape == (N, 8)

    def test_wrong_order_rejected_at_build(self):
        with pytest.raises(ValueError, match="declared"):
            _pack(PARTS, b=(), a=(2,), c=(3,))

    def test_missing_and_extra_named(self):
        with pytest.raises(ValueError, match=r"missing \['c'\], extra \['d'\]"):
            _pack(PARTS, a=(2,), b=(), d=(3,))

    def test_wrong_width_rejected_on_first_read(self):
        node, ext = _pack(PARTS, a=(2,), b=(), c=(4,))
        ext["a"].set(torch.ones(N, 2))
        ext["b"].set(torch.ones(N))
        ext["c"].set(torch.ones(N, 4))
        with pytest.raises(ValueError, match="c 4 != 3"):
            node.out
