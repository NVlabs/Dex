"""Capture lifetime regression tests with queued work and real CPU tensors."""

import contextlib
import gc
import sys
import weakref
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

from dex_tensors.engine import Graph, GraphError, Tick, build, capture_tick, external


class FakeStream:
    device = torch.device("cuda:0")

    def wait_stream(self, other: "FakeStream") -> None:
        pass


class FakeGraph:
    def __init__(self, backend: "FakeCuda") -> None:
        self.backend = backend
        self.targets: list[weakref.ReferenceType[torch.Tensor]] = []
        self.retired = False

    def replay(self) -> None:
        assert not self.retired, "raw recording replayed after retirement"
        self.backend.pending.extend(self.targets)

    def reset(self) -> None:
        assert not self.backend.pending, "recording retired before queued work completed"
        self.retired = True
        self.targets.clear()


class FakeCuda:
    def __init__(self) -> None:
        self.recording: FakeGraph | None = None
        self.pending: list[weakref.ReferenceType[torch.Tensor]] = []
        self.synchronized: list[torch.device | None] = []

    @contextlib.contextmanager
    def graph(self, graph: FakeGraph, *, stream: FakeStream) -> Iterator[None]:
        self.recording = graph
        try:
            yield
        finally:
            self.recording = None

    def add(self, tensor: torch.Tensor) -> None:
        if self.recording is not None:
            self.recording.targets.append(weakref.ref(tensor))
        tensor.add_(1)

    def synchronize(self, device: torch.device | None = None) -> None:
        self.synchronized.append(device)
        for ref in self.pending:
            tensor = ref()
            assert tensor is not None, "buffer freed before queued work completed"
            tensor.add_(1)
        self.pending.clear()


@pytest.fixture
def cuda(monkeypatch: pytest.MonkeyPatch) -> FakeCuda:
    backend = FakeCuda()
    monkeypatch.setitem(sys.modules, "warp", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: FakeStream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: FakeStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", backend.synchronize)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: FakeGraph(backend))
    monkeypatch.setattr(torch.cuda, "graph", backend.graph)
    return backend


def test_release_retires_capture_before_freeing_buffers(cuda: FakeCuda) -> None:
    with build("captured") as graph:
        source = external("source", shape=(3,))
    program = graph.program(tick=lambda: cuda.add(source.read()))
    capture = capture_tick(program.tick)
    tensor_ref = weakref.ref(source.read())
    capture.replay()

    program.release_buffers()

    with pytest.raises(GraphError, match="released"):
        capture.replay()
    assert not cuda.pending
    assert capture.graph.retired
    assert tensor_ref() is None


def test_dropped_capture_still_drains_submitted_work(cuda: FakeCuda) -> None:
    with build("dropped_capture") as graph:
        source = external("source", shape=(3,))
    program = graph.program()
    capture = capture_tick(lambda: cuda.add(source.read()), warmup=0)
    tensor_ref = weakref.ref(source.read())
    capture_ref = weakref.ref(capture)
    capture.replay()
    del capture
    gc.collect()
    assert capture_ref() is None

    program.release_buffers()

    assert not cuda.pending
    assert tensor_ref() is None


@pytest.mark.parametrize("access", ["handle", "buffer", "stage", "set", "write"])
def test_graph_access_without_program_entries_is_tracked(cuda: FakeCuda, access: str) -> None:
    with build("direct_access") as graph:
        tick = Tick()
        source = external("source", shape=(3,))
    graph.reset()
    program = graph.program()

    def fn() -> None:
        if access == "handle":
            cuda.add(tick.tick)
        elif access == "buffer":
            cuda.add(graph.buffer("Tick.tick"))
        elif access == "stage":
            tick.step()
        elif access == "set":
            source.set(torch.ones(3))
        elif access == "write":
            source.write_(torch.ones(3))
        else:
            raise AssertionError(access)

    capture = capture_tick(fn, warmup=0)

    program.release_buffers()

    with pytest.raises(GraphError, match="released"):
        capture.replay()


def test_explicit_owner_for_previously_fetched_tensor(cuda: FakeCuda) -> None:
    with build("explicit_owner") as graph:
        source = external("source", shape=(3,))
    program = graph.program()
    held = source.read()
    capture = capture_tick(lambda: cuda.add(held), owners=[graph], warmup=0)
    capture.replay()

    program.release_buffers()
    program.release_buffers()

    with pytest.raises(GraphError, match="released"):
        capture.replay()
    assert torch.equal(held, torch.full((3,), 2.0))


def test_previously_fetched_tensor_requires_explicit_owner(cuda: FakeCuda) -> None:
    with build("missing_owner"):
        source = external("source", shape=(3,))
    held = source.read()
    with pytest.raises(GraphError, match="no buffer owner.*owners="):
        capture_tick(lambda: cuda.add(held), warmup=0)


def test_released_owner_cannot_be_captured(cuda: FakeCuda) -> None:
    with build("released_owner") as graph:
        source = external("source", shape=(3,))
    held = source.read()
    graph.program().release_buffers()
    with pytest.raises(GraphError, match="released graph"):
        capture_tick(lambda: cuda.add(held), owners=[graph], warmup=0)


def test_releasing_one_owner_retires_only_its_recordings(cuda: FakeCuda) -> None:
    with build("first") as first:
        a = external("a", shape=(3,))
    with build("second") as second:
        b = external("b", shape=(3,))
    first_program, second_program = first.program(), second.program()
    shared = capture_tick(lambda: (cuda.add(a.read()), cuda.add(b.read())), warmup=0)
    independent = capture_tick(lambda: cuda.add(b.read()), warmup=0)

    first_program.release_buffers()

    with pytest.raises(GraphError, match="first.*released"):
        shared.replay()
    independent.replay()
    cuda.synchronize()
    assert torch.equal(b.read(), torch.full((3,), 3.0))
    second_program.release_buffers()
    with pytest.raises(GraphError, match="released"):
        independent.replay()


@pytest.mark.parametrize("release_explicit", [False, True])
def test_explicit_owner_combines_with_inferred_owner(
    cuda: FakeCuda, release_explicit: bool
) -> None:
    with build("observed") as first:
        a = external("a", shape=(3,))
    with build("prefetched") as second:
        b = external("b", shape=(3,))
    held = b.read()
    tensor_ref = weakref.ref(held)
    capture = capture_tick(
        lambda value=held: (cuda.add(a.read()), cuda.add(value)), owners=[second], warmup=0
    )
    del held
    capture.replay()

    released, live = (second, first) if release_explicit else (first, second)
    released.program().release_buffers()

    assert not live.released
    assert not cuda.pending
    if release_explicit:
        assert tensor_ref() is None
    else:
        assert tensor_ref() is b.read()
    with pytest.raises(GraphError, match=f"{released.name}.*released"):
        capture.replay()
    live.program().release_buffers()
    assert tensor_ref() is None


def test_unrelated_live_graph_does_not_block_capture(cuda: FakeCuda) -> None:
    with build("captured") as first:
        a = external("a", shape=(3,))
    with build("unrelated") as second:
        external("b", shape=(3,))

    capture = capture_tick(lambda: cuda.add(a.read()), warmup=0)

    second.program().release_buffers()
    capture.replay()
    cuda.synchronize()
    assert torch.equal(a.read(), torch.full((3,), 2.0))
    first.program().release_buffers()
    with pytest.raises(GraphError, match="released"):
        capture.replay()


@pytest.mark.parametrize("collect_before_capture", [False, True])
def test_unreachable_same_named_graph_does_not_block_capture(
    cuda: FakeCuda, collect_before_capture: bool
) -> None:
    def abandoned_graph() -> weakref.ReferenceType[Graph]:
        with build("lift_distill") as abandoned:
            Tick()
        abandoned.reset()
        return weakref.ref(abandoned)

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        graph_ref = abandoned_graph()
        assert graph_ref() is not None
        if collect_before_capture:
            gc.collect()
            assert graph_ref() is None
        with build("lift_distill") as graph:
            source = external("source", shape=(3,))
        capture = capture_tick(lambda: cuda.add(source.read()), warmup=0)
        capture.replay()
        cuda.synchronize()
        assert torch.equal(source.read(), torch.full((3,), 2.0))
        graph.program().release_buffers()
        with pytest.raises(GraphError, match="released"):
            capture.replay()
    finally:
        if was_enabled:
            gc.enable()


def test_released_and_collected_graphs_do_not_require_owners(cuda: FakeCuda) -> None:
    with build("captured") as first:
        a = external("a", shape=(3,))
    with build("released") as released:
        external("b", shape=(3,))
    released.program().release_buffers()
    with build("collected") as collected:
        external("c", shape=(3,))
    graph_ref = weakref.ref(collected)
    del collected
    gc.collect()
    assert graph_ref() is None

    capture = capture_tick(lambda: cuda.add(a.read()), warmup=0)
    capture.replay()
    cuda.synchronize()
    assert torch.equal(a.read(), torch.full((3,), 2.0))
    first.program().release_buffers()
    with pytest.raises(GraphError, match="released"):
        capture.replay()


def test_failed_capture_restores_tracking_scope(cuda: FakeCuda) -> None:
    with build("failed") as graph:
        source = external("source", shape=(3,))
    program = graph.program()

    def fail() -> None:
        source.read()
        raise ValueError("tick failed")

    with pytest.raises(ValueError, match="tick failed"):
        capture_tick(fail, warmup=0)
    program.release_buffers()
    assert graph.released


def test_release_in_capturing_context_is_refused(cuda: FakeCuda) -> None:
    with build("release_inside_capture") as graph:
        source = external("source", shape=(3,))
    program = graph.program()
    with pytest.raises(GraphError, match="during CUDA capture"):
        capture_tick(program.release_buffers, warmup=0)
    assert not graph.released
    assert torch.equal(source.read(), torch.zeros(3))
    program.release_buffers()


def test_synchronization_failure_keeps_buffers_live(
    cuda: FakeCuda, monkeypatch: pytest.MonkeyPatch
) -> None:
    with build("failed_sync") as graph:
        source = external("source", shape=(3,))
    program = graph.program()
    capture = capture_tick(lambda: cuda.add(source.read()), warmup=0)
    tensor_ref = weakref.ref(source.read())

    def fail(device: torch.device) -> None:
        raise RuntimeError("synchronization failed")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    with pytest.raises(RuntimeError, match="synchronization failed"):
        program.release_buffers()
    assert not program.released
    assert tensor_ref() is source.read()
    capture.replay()
    monkeypatch.setattr(torch.cuda, "synchronize", cuda.synchronize)
    program.release_buffers()
    assert tensor_ref() is None


@pytest.mark.gpu
@pytest.mark.parametrize("drop_capture", [False, True])
def test_cuda_release_after_replay_on_another_stream(drop_capture: bool) -> None:
    with build("cuda_lifetime", info=SimpleNamespace(device="cuda")) as graph:
        source = external("source", shape=(1024,))
    program = graph.program(tick=lambda: source.read().add_(1))
    capture = capture_tick(program.tick)
    held = source.read()
    held.zero_()
    replay_stream = torch.cuda.Stream()
    replay_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(replay_stream):
        capture.replay()
    if drop_capture:
        del capture
        gc.collect()

    program.release_buffers()

    assert torch.equal(held, torch.ones_like(held))
    if not drop_capture:
        with pytest.raises(GraphError, match="released"):
            capture.replay()
