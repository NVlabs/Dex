"""Independent frame-history expectations for the training observation delay rings."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import ExternalInput, Graph, build, external

from dextrah.nodes.delay import (
    CameraDelayNodeCfg,
    DelaySelectNode,
    ObservationDelayNode,
    ObservationDelayNodeCfg,
    TactileDelayNodeCfg,
    delayed,
)
from dextrah.program.bases import Info


@dataclass
class DelayGraph:
    graph: Graph
    node: ObservationDelayNode
    select: DelaySelectNode
    inputs: dict[str, ExternalInput]
    shapes: dict[str, tuple[int, ...]]
    dtypes: dict[str, torch.dtype]
    started: bool = False

    def push(self, frame: int) -> dict[str, torch.Tensor]:
        if self.started:
            self.node.step()
        for name, source in self.inputs.items():
            source.set(torch.full(self.shapes[name], frame, dtype=self.dtypes[name]))
        self.started = True
        return self.read()

    def read(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self.select, name).clone() for name in self.inputs}


def camera_cfg(
    *,
    delay: tuple[int, int] = (2, 2),
    phase: tuple[float, float] = (0.0, 0.0),
    skew: tuple[float, float] = (0.0, 0.0),
    capacity: int = 2,
) -> CameraDelayNodeCfg:
    return CameraDelayNodeCfg(
        channels=("img_left_raw", "img_right_raw", "depth_left", "mask_right"),
        channel_lanes=(0, 1, 0, 1),
        delay_steps=delay,
        delay_fraction=phase,
        lane_fractions=((0.0, 0.0), skew),
        capacity=capacity,
    )


def camera_graph(cfg: CameraDelayNodeCfg, num_envs: int = 4) -> DelayGraph:
    shapes = {
        "img_left_raw": (num_envs, 2, 3, 3),
        "img_right_raw": (num_envs, 2, 3, 3),
        "depth_left": (num_envs, 1, 2, 3),
        "mask_right": (num_envs, 1, 2, 3),
    }
    dtypes = {
        "img_left_raw": torch.uint8,
        "img_right_raw": torch.uint8,
        "depth_left": torch.float32,
        "mask_right": torch.float32,
    }
    with build("delay", info=Info(num_envs, "cpu")) as graph:
        inputs = {
            name: external(name, shape=shape, dtype=dtypes[name]) for name, shape in shapes.items()
        }
        node, served = delayed(
            cfg,
            SimpleNamespace(num_envs=num_envs, device="cpu"),
            "camera",
            inputs,
        )
    node.step()  # Allocate from the startup source, then begin a fresh episode.
    graph.reset()
    return DelayGraph(graph, node, served["img_left_raw"].node, inputs, shapes, dtypes)


def scalar_frames(values: torch.Tensor) -> torch.Tensor:
    return values.reshape(values.shape[0], -1)[:, 0].long()


@pytest.mark.parametrize("delay", [1, 2, 4])
def test_integer_delay_and_wraparound_preserve_every_pixel(delay: int) -> None:
    rig = camera_graph(camera_cfg(delay=(delay, delay), capacity=delay))
    history: list[dict[str, torch.Tensor]] = []
    for frame in range(17):
        if frame:
            rig.node.step()
        sample = {}
        for name, source in rig.inputs.items():
            shape = rig.shapes[name]
            pixels = torch.arange(torch.Size(shape).numel()).reshape(shape)
            sample[name] = (pixels + frame * 7).to(rig.dtypes[name])
            source.set(sample[name])
        history.append(sample)
        expected = history[max(0, frame - delay)]
        for name, actual in rig.read().items():
            assert actual.shape == rig.shapes[name]
            assert actual.dtype == rig.dtypes[name]
            assert torch.equal(actual, expected[name]), (frame, name)


def test_reset_serves_newest_then_repeats_first_post_reset_frame() -> None:
    rig = camera_graph(camera_cfg())
    for frame in range(10, 17):
        before = rig.push(frame)
    ids = torch.tensor([1, 3])
    rig.graph.reset(ids)
    for name, source in rig.inputs.items():
        values = torch.full(rig.shapes[name], 16, dtype=rig.dtypes[name])
        values[ids] = 200
        source.set(values)
    for name, value in rig.read().items():
        assert torch.all(value[ids] == 200)
        assert torch.equal(value[[0, 2]], before[name][[0, 2]])
    for frame, reset_expected, untouched_expected in [
        (17, 200, 15),
        (18, 200, 16),
        (19, 17, 17),
        (20, 18, 18),
    ]:
        for value in rig.push(frame).values():
            assert torch.all(value[ids] == reset_expected)
            assert torch.all(value[[0, 2]] == untouched_expected)
    rig.graph.reset(torch.empty(0, dtype=torch.long))
    for value in rig.push(21).values():
        assert torch.all(value == 19)


def test_reads_and_source_updates_do_not_advance_ring() -> None:
    rig = camera_graph(camera_cfg())
    for frame in range(4):
        expected = rig.push(frame)
    pointers = {name: getattr(rig.select, name).data_ptr() for name in rig.inputs}
    for name, source in rig.inputs.items():
        source.set(torch.full(rig.shapes[name], 99, dtype=rig.dtypes[name]))
    for _ in range(3):
        for name, value in rig.read().items():
            assert torch.equal(value, expected[name])
            assert getattr(rig.select, name).data_ptr() == pointers[name]
    rig.node.step()
    for value in rig.read().values():
        assert torch.all(value == 2)


def test_fixed_integer_delay_consumes_no_randomness() -> None:
    state = torch.get_rng_state().clone()
    rig = camera_graph(camera_cfg())
    for frame in range(8):
        rig.push(frame)
    rig.graph.reset(torch.tensor([0, 2]))
    assert torch.equal(torch.get_rng_state(), state)


def test_fraction_only_selects_live_or_previous_observation() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(823)
        rig = camera_graph(camera_cfg(delay=(0, 0), phase=(0.5, 0.5), capacity=1), 128)
        saw_live = saw_held = False
        for frame in range(12):
            values = scalar_frames(rig.push(frame)["img_left_raw"])
            assert torch.all((values == frame) | (values == max(0, frame - 1)))
            if frame:
                saw_live |= bool(torch.any(values == frame))
                saw_held |= bool(torch.any(values == frame - 1))
        assert saw_live and saw_held


def test_pair_shares_draws_and_each_modality_follows_its_eye() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(142)
        rig = camera_graph(camera_cfg(delay=(1, 3), phase=(0.5, 0.5), capacity=4), num_envs=256)
        ages = []
        for frame in range(1, 65):
            values = rig.push(frame)
            left = scalar_frames(values["img_left_raw"])
            for value in values.values():
                assert torch.equal(scalar_frames(value), left)
            if frame > 6:
                ages.append(frame - left)
        ages = torch.stack(ages)
        episode_delays = ages.amin(dim=0)
        assert set(episode_delays.tolist()) == {1, 2, 3}
        assert torch.equal(ages.amax(dim=0), episode_delays + 1)
        assert 0.4 < (ages - episode_delays).float().mean() < 0.6


def test_pair_skew_lags_only_second_eye_and_never_rewinds() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(711)
        rig = camera_graph(
            camera_cfg(delay=(1, 1), phase=(0.5, 0.5), skew=(0.5, 0.5), capacity=3), 128
        )
        previous = torch.zeros((2, 128), dtype=torch.long)
        saw_skew = False
        for frame in range(1, 50):
            values = rig.push(frame)
            current = torch.stack(
                [scalar_frames(values[name]) for name in ("img_left_raw", "img_right_raw")]
            )
            assert torch.all(current >= previous)
            assert torch.all(current[1] <= current[0])
            assert torch.all(current[0] - current[1] <= 1)
            assert torch.equal(scalar_frames(values["depth_left"]), current[0])
            assert torch.equal(scalar_frames(values["mask_right"]), current[1])
            saw_skew |= bool(torch.any(current[1] < current[0]))
            previous = current
        assert saw_skew


def test_independent_streams_draw_phase_per_environment_and_redraw_at_reset() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(821)
        cfg = camera_cfg(delay=(1, 1), phase=(0.05, 0.95))
        first, second = camera_graph(cfg, 64), camera_graph(cfg, 64)

        def hold_rates() -> tuple[torch.Tensor, torch.Tensor]:
            holds = [[], []]
            for frame in range(1, 100):
                for index, rig in enumerate((first, second)):
                    values = scalar_frames(rig.push(frame)["img_left_raw"])
                    if frame > 3:
                        holds[index].append((frame - values - 1).float())
            return torch.stack(holds[0]).mean(0), torch.stack(holds[1]).mean(0)

        before, independent = hold_rates()
        # A per-step redraw collapses all envs near 0.5; an episode draw retains
        # substantial variation across envs and differs between independent streams.
        assert before.std() > 0.15
        assert (before - independent).abs().mean() > 0.15
        first.graph.reset(torch.arange(32))
        after, _ = hold_rates()
        assert (after[:32] - before[:32]).abs().mean() > 0.15
        assert (after[32:] - before[32:]).abs().mean() < 0.12


def test_fingers_have_independent_holds_and_partial_reset() -> None:
    n = 128
    cfg = TactileDelayNodeCfg(
        channels=("sharpa_tactile_deform_raw",),
        delay_steps=(1, 1),
        delay_fraction=(0.0, 0.0),
        lane_fractions=((0.0, 0.0), (0.5, 0.5), (0.5, 0.5)),
        capacity=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(813)
        with build("tactile_delay", info=Info(n, "cpu")) as graph:
            source = external("raw", shape=(n, 3, 2, 2), dtype=torch.uint8)
            node, served = delayed(
                cfg,
                SimpleNamespace(num_envs=n, device="cpu"),
                "tactile",
                {"sharpa_tactile_deform_raw": source},
            )
        select = served["sharpa_tactile_deform_raw"].node
        node.step()
        graph.reset()
        previous = torch.zeros((n, 3), dtype=torch.long)
        mismatches = 0
        for frame in range(1, 40):
            node.step()
            source.set(torch.full((n, 3, 2, 2), frame, dtype=torch.uint8))
            current = select.sharpa_tactile_deform_raw[:, :, 0, 0].long()
            assert torch.all(current >= previous)
            if frame > 3:
                assert torch.all(current[:, 0] == frame - 1)
                assert torch.all((current[:, 1:] == frame - 1) | (current[:, 1:] == frame - 2))
                mismatches += int(torch.count_nonzero(current[:, 1] != current[:, 2]))
            previous = current
        assert mismatches > n
        graph.reset(torch.tensor([0]))
        reset_frame = torch.full((n, 3, 2, 2), 39, dtype=torch.uint8)
        reset_frame[0] = 0
        source.set(reset_frame)
        assert torch.all(select.sharpa_tactile_deform_raw[0] == 0)
        node.step()
        source.set(torch.full((n, 3, 2, 2), 40, dtype=torch.uint8))
        assert torch.all(select.sharpa_tactile_deform_raw[0] == 0)
        assert torch.all(select.sharpa_tactile_deform_raw[1:] < 40)


@pytest.mark.parametrize(
    "field", ["channels", "delay_steps", "delay_fraction", "lane_fractions", "capacity"]
)
def test_cfg_refuses_missing_required_field(field: str) -> None:
    fields = dict(
        channels=("raw",),
        delay_steps=(1, 1),
        delay_fraction=(0.0, 0.0),
        lane_fractions=((0.0, 0.0),),
        capacity=2,
    )
    del fields[field]
    with pytest.raises(TypeError, match=field):
        ObservationDelayNodeCfg(**fields)


@pytest.mark.parametrize(
    "field,value",
    [
        ("delay_steps", (-1, 1)),
        ("delay_steps", (3, 1)),
        ("delay_steps", (0.5, 1)),
        ("delay_steps", (False, 1)),
        ("delay_steps", (1, 1, 1)),
        ("delay_fraction", (0.0, 0.0, 0.5)),
        ("lane_fractions", ((0.0, 0.0), (0.0, 0.0, 0.5))),
        ("delay_fraction", (-0.1, 0.2)),
        ("delay_fraction", (0.1, 1.0)),
        ("delay_fraction", (0.9, 0.2)),
        ("delay_fraction", (0.0, float("nan"))),
        ("lane_fractions", ((0.0, 0.0), (-0.1, 0.5))),
        ("lane_fractions", ((0.0, 0.0), (0.5, 1.0))),
        ("capacity", 1),
        ("capacity", 3),
        ("capacity", 0),
        ("capacity", 2.5),
        ("channels", ()),
        ("channels", ("raw", "raw")),
        ("lane_fractions", ()),
        ("channel_lanes", (0, 2, 0, 1)),
        ("channel_lanes", (0,)),
    ],
)
def test_cfg_refuses_invalid_ranges(
    field: str,
    value: tuple[int | float | str, ...] | tuple[tuple[float, float], ...] | int | float,
) -> None:
    with pytest.raises((TypeError, ValueError), match=field):
        replace(camera_cfg(), **{field: value})


def test_cfg_refuses_all_zero_and_capacity_missing_fractional_slot() -> None:
    with pytest.raises(ValueError, match="zero"):
        camera_cfg(delay=(0, 0))
    with pytest.raises(ValueError, match="capacity"):
        camera_cfg(delay=(2, 2), phase=(0.5, 0.5), skew=(0.5, 0.5), capacity=3)


def test_select_writes_into_one_output_buffer() -> None:
    delay = camera_graph(camera_cfg(delay=(1, 1), capacity=1))
    first = {name: getattr(delay.select, name) for name in delay.inputs}
    for frame in range(1, 5):
        served = delay.push(frame)
        for name, value in served.items():
            assert getattr(delay.select, name) is first[name]
            # one step back; the episode's first frame repeats until an older one exists
            assert torch.all(scalar_frames(value) == max(frame - 1, 1))
