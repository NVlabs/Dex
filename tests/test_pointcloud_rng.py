"""dextrah.geometry.point_cloud is RNG-neutral.

The point-cloud sample runs on the FIRST RESET of every task that declares
``object_pc_local`` (the registered Lift-Program ids default to the primitive
source that samples it). It used to call ``torch.manual_seed(seed)``, which
reseeds every CUDA generator too, and restored only the CPU/numpy states — so
every rank's device-side randomization (spawn draws, noise nodes) restarted at
``cfg.pc_seed`` regardless of the run's ``--seed``. The sampler now draws from
dedicated generators and never touches the global streams.
"""

import ast
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

MODULE = Path(__file__).resolve().parents[1] / "src" / "dextrah" / "geometry" / "point_cloud.py"


def _load_module():
    # the module imports Kit's omni.usd at import time (stage access inside the
    # sampler); the pure helpers under test need neither — stub it when absent
    pytest.importorskip("pxr")
    if "omni.usd" not in sys.modules:
        try:
            import omni.usd  # noqa: F401
        except ImportError:
            omni = sys.modules.setdefault("omni", types.ModuleType("omni"))
            usd = types.ModuleType("omni.usd")
            usd.get_context = lambda: None
            omni.usd = usd
            sys.modules["omni.usd"] = usd
    pytest.importorskip("isaaclab.sim")
    return importlib.import_module("dextrah.geometry.point_cloud")


def test_sampler_never_reseeds_or_restores_the_global_streams():
    """Source-level guard: no global reseed / state juggling anywhere in the
    module (the per-call generators make them unnecessary)."""
    tree = ast.parse(MODULE.read_text())
    calls = {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    forbidden = {
        "torch.manual_seed",
        "torch.cuda.manual_seed",
        "torch.cuda.manual_seed_all",
        "torch.seed",
        "np.random.seed",
        "numpy.random.seed",
        "torch.set_rng_state",
        "torch.get_rng_state",
        "np.random.set_state",
        "np.random.get_state",
    }
    assert not (calls & forbidden), sorted(calls & forbidden)


def test_farthest_point_sampling_with_a_generator_leaves_the_global_stream_untouched():
    pc = _load_module()
    pts = torch.rand(64, 3, generator=torch.Generator().manual_seed(1))
    before = torch.get_rng_state().clone()
    np_before = np.random.get_state()[1].copy()
    g = torch.Generator().manual_seed(42)
    idx_a = pc.farthest_point_sampling(pts, 8, generator=g)
    assert torch.equal(torch.get_rng_state(), before)
    assert np.array_equal(np.random.get_state()[1], np_before)
    # deterministic in the seed, and a different seed starts elsewhere
    idx_b = pc.farthest_point_sampling(pts, 8, generator=torch.Generator().manual_seed(42))
    assert torch.equal(idx_a, idx_b)
    assert len(set(idx_a.tolist())) == 8


def test_sampler_signature_threads_the_generators():
    """The sampler builds its own numpy Generator and torch Generator from
    ``seed`` and hands them to every draw (trimesh's surface sample, FPS)."""
    src = MODULE.read_text()
    assert "np.random.default_rng(seed)" in src
    assert "torch_rng = torch.Generator(device=device)" in src
    assert "seed=np_rng" in src
    assert src.count("generator=torch_rng") == 2
