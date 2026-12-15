"""Policy bytes against the live per-finger sensor blur, including delayed frames."""

from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.nodes.delay import TactileDelayNodeCfg, delayed
from dextrah.nodes.tactile import TactilePreprocNodeCfg
from dextrah.program.bases import Info
from dextrah.tacmap_sensor.torch_jit_utils import tacmap_blur, tacmap_blur_kernel


def sensor_bytes(maps: torch.Tensor, step: int, blur: bool) -> torch.Tensor:
    """Apply the sensor's live helper separately to each finger's (N,H,W) map."""
    kernel = tacmap_blur_kernel(step, device=maps.device) if blur else None
    if kernel is None:
        return maps.clone()
    weights, padding = kernel
    return torch.stack(
        [tacmap_blur(maps[:, finger], weights, padding) for finger in range(maps.shape[1])],
        dim=1,
    )


def sample_maps(step: int, generation: int) -> torch.Tensor:
    """Distinct fingers/envs, edge impulses, empty contact and saturated contact."""
    side = 240 // step
    generator = torch.Generator().manual_seed(617 + generation)
    maps = torch.randint(0, 256, (3, 5, side, side), generator=generator, dtype=torch.uint8)
    maps[0, 0].zero_()
    maps[0, 0, 0, 0] = 255
    maps[1, 1].fill_(255)
    maps[2, 2].zero_()
    return maps


@pytest.mark.parametrize("step", [1, 2, 4, 16])
@pytest.mark.parametrize("blur", [False, True])
def test_policy_bytes_match_per_finger_sensor_blur(step: int, blur: bool) -> None:
    maps = sample_maps(step, 0)
    with build("blur_oracle", info=Info(3, "cpu")):
        raw = external("raw", shape=tuple(maps.shape), dtype=torch.uint8)
        node = TactilePreprocNodeCfg(blur=blur, resolution_step=step).make(deform_raw=raw)
    for generation in range(2):
        maps = sample_maps(step, generation)
        before = maps.clone()
        raw.set(maps)
        actual = node.sharpa_tactile_deform.clone()
        expected = sensor_bytes(maps, step, blur).float() / 255.0
        assert actual.dtype == torch.float32
        assert torch.equal(actual, expected)
        assert torch.equal(maps, before), "preprocessing changed the raw recording"
        assert torch.equal(node.sharpa_tactile_deform, expected), "a repeated read blurred twice"


@pytest.mark.parametrize("blur", [False, True])
def test_blur_move_preserves_delay_lanes_and_partial_reset(blur: bool) -> None:
    step = 4
    initial = sample_maps(step, 0)
    env = SimpleNamespace(num_envs=3, device="cpu")
    cfg = TactileDelayNodeCfg(
        channels=("maps",),
        delay_steps=(1, 2),
        delay_fraction=(0.2, 0.6),
        lane_fractions=((0.0, 0.0), (0.2, 0.4), (0.4, 0.7), (0.1, 0.3), (0.3, 0.5)),
        capacity=4,
    )
    with build("blur_delay_oracle", info=Info(3, "cpu")):
        raw = external("raw", shape=tuple(initial.shape), dtype=torch.uint8)
        old = external("old", shape=tuple(initial.shape), dtype=torch.uint8)
        raw_ring, raw_served = delayed(cfg, env, "raw", {"maps": raw})
        old_ring, old_served = delayed(cfg, env, "old", {"maps": old})
        preproc = TactilePreprocNodeCfg(blur=blur, resolution_step=step).make(
            deform_raw=raw_served["maps"],
        )
    raw.set(initial)
    old.set(sensor_bytes(initial, step, blur))
    with torch.random.fork_rng(devices=[]):
        for ring in (raw_ring, old_ring):
            ring.step()
            torch.manual_seed(930)
            ring.reset()
        for generation in range(12):
            if generation:
                for ring in (raw_ring, old_ring):
                    torch.manual_seed(1000 + generation)
                    ring.step()
            if generation == 6:
                for ring in (raw_ring, old_ring):
                    torch.manual_seed(731)
                    ring.reset(torch.tensor([1]))
            maps = sample_maps(step, generation)
            raw.set(maps)
            old.set(sensor_bytes(maps, step, blur))
            expected = old_served["maps"].node.maps.float() / 255.0
            assert torch.equal(preproc.sharpa_tactile_deform, expected), generation
