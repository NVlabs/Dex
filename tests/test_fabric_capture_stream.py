"""CPU contracts for shared Fabric capture-stream ownership."""

import importlib
from concurrent.futures import ThreadPoolExecutor
from threading import local
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from dextrah.fabric import adapter as adapter_module
from dextrah.fabric import build as build_module


def test_displacement_step_recomputes_acceleration_from_held_inputs() -> None:
    from fabrics_sim.integrator.integrators import DisplacementIntegrator

    def fabric(
        q: torch.Tensor, qd: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        matrix = torch.eye(2).repeat(2, 1, 1)
        return matrix, q + qd, matrix

    integrator = DisplacementIntegrator(fabric)
    q = torch.ones(2, 2)
    qd = torch.full((2, 2), 0.2)
    first = integrator.step(q, qd, torch.zeros(2, 2), 0.01)
    second = integrator.step(q, qd, torch.full((2, 2), 1000.0), 0.01)
    for actual, expected in zip(first, second, strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.fixture
def stream_owner(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, type]:
    module = importlib.import_module("dextrah.fabric.capture")
    monkeypatch.setattr(module, "_capture_streams", local())

    class Stream:
        def __init__(self, device: torch.device) -> None:
            self.device = device

    def current_stream(device: str | torch.device) -> Stream:
        device = torch.device(device)
        if device.index is None:
            device = torch.device("cuda:0")
        return Stream(device)

    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    return module, Stream


def test_stream_owner_canonicalizes_devices_and_survives_reload(
    stream_owner: tuple[ModuleType, type],
) -> None:
    module, stream_type = stream_owner
    stream = module.sequential_capture_stream("cuda")
    assert module.sequential_capture_stream(torch.device("cuda:0")) is stream
    assert build_module.sequential_capture_stream("cuda:0") is stream
    other = module.sequential_capture_stream("cuda:1")
    assert other is not stream and other.device == torch.device("cuda:1")
    importlib.reload(module)
    assert module.sequential_capture_stream("cuda:0") is stream
    assert module.sequential_capture_stream("cuda:1") is other
    assert build_module.sequential_capture_stream("cuda:0") is stream
    assert all(isinstance(value, stream_type) for value in module._capture_streams.streams.values())


def test_stream_owner_isolates_host_threads(stream_owner: tuple[ModuleType, type]) -> None:
    module, _ = stream_owner
    main_stream = module.sequential_capture_stream("cuda:0")
    with ThreadPoolExecutor(max_workers=1) as executor:
        thread_stream = executor.submit(module.sequential_capture_stream, "cuda:0").result()
        assert executor.submit(module.sequential_capture_stream, "cuda:0").result() is thread_stream
    assert thread_stream is not main_stream
    assert module.sequential_capture_stream("cuda:0") is main_stream


@pytest.mark.parametrize("explicit_stream", [False, True])
def test_generic_adapter_forwards_only_caller_supplied_stream(
    monkeypatch: pytest.MonkeyPatch, explicit_stream: bool
) -> None:
    fabric = Mock(
        num_joints=2,
        arm_parts=[{"name": "arm", "joint_indices": [0]}],
        cspace_parts=[{"name": "hand", "type": "hand", "joint_indices": [1]}],
        default_config=torch.zeros(2, 2),
    )
    fabric.speed_controlled_taskmaps.return_value = ["arm_cspace", "hand_cspace"]
    world = Mock()
    world.get_object_ids.return_value = (None, None, None, None)
    monkeypatch.setattr(
        adapter_module,
        "torch",
        SimpleNamespace(
            device=torch.device,
            zeros=lambda *shape, device: torch.zeros(*shape),
            ones=lambda *shape, device: torch.ones(*shape),
        ),
    )
    stream = Mock() if explicit_stream else None
    kwargs = {"capture_stream": stream} if explicit_stream else {}
    with (
        patch("fabrics_sim.utils.utils.initialize_warp"),
        patch("fabrics_sim.worlds.world_mesh_model.WorldMeshesModel", return_value=world),
        patch("fabrics_sim.fabrics.global_fabric.GlobalFabric", autospec=True, return_value=fabric),
        patch("fabrics_sim.integrator.integrators.DisplacementIntegrator"),
        patch(
            "fabrics_sim.utils.utils.capture_fabric",
            autospec=True,
            return_value=(None, None, None, None),
        ) as capture,
    ):
        adapter_module.GlobalFabricAdapter("kuka_allegro", 2, "pose", 0.01, **kwargs)
    assert capture.call_args.kwargs.get("capture_stream") is stream


def test_adapter_requires_cuda_before_initializing_warp() -> None:
    with (
        patch(
            "fabrics_sim.utils.utils.initialize_warp", side_effect=AssertionError("setup reached")
        ),
        pytest.raises(ValueError, match="requires a CUDA device"),
    ):
        adapter_module.GlobalFabricAdapter("kuka_allegro", 2, "pose", 0.01, device="cpu")


def test_explicit_stream_rejected_without_a_private_graph() -> None:
    with (
        patch(
            "fabrics_sim.utils.utils.initialize_warp", side_effect=AssertionError("setup reached")
        ),
        pytest.raises(ValueError, match="capture_stream requires the private graph"),
    ):
        adapter_module.GlobalFabricAdapter(
            "kuka_allegro",
            2,
            "pose",
            0.01,
            eager=True,
            capture_stream=Mock(),
        )
