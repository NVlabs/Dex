"""CUDA-graph capture of a deploy-process tick.

The unit of capture is the per-process tick callable the deploy runtime
already runs eagerly: touch the pinned cuts, run the process's stepping
entries (the real training hooks), resolve the plan's output ports. The
same callable is warmed up and then recorded — the recorded kernels are
the tick's kernels by construction.

Caller contract (the static-buffer discipline):

- pin() every cut to a STATIC buffer before reset; apply per-tick inputs
  by ``copy_`` into those buffers — never reassign them. Driver-side
  entry arguments (the action) must be a fixed staging tensor, copied
  into each tick.
- the tick callable must itself ``touch()`` every cut it consumes: at
  record time that marks every member memo stale so its kernels are
  recorded (a clean memo would be silently skipped and its output frozen
  into the replay); on replay the callable's Python never runs, so the
  touches cost nothing.
- ``reset()`` stays eager: owned buffers are rewritten in place
  (strict-copy preserves identity), so the recording survives resets.
- after capture, replay ticks are: ``copy_`` inputs into the pinned
  buffers (NO touch — flags must stay clean so nothing eagerly
  recomputes), ``replay()``, then read outputs with ``graph.buffer(key)``
  (raw buffer access — resolution would re-run stale members that the
  replay already computed).

Warp-aware: warp kernels (FK, the eager fabric substep loop) are
recorded by scoping warp to the capture stream (``wp.stream_from_torch``
+ ``ScopedStream`` — the capture_fabric idiom). The fabric adapter must
run its substep loop raw (``FabricNodeCfg.eager=True``): its private
CUDA-graph replay cannot nest inside this recording.

CUDA graphs are not serializable — capture happens at deploy startup on
the target device, every run.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import torch

from ._core import GraphError

if TYPE_CHECKING:
    from ._graph import Graph

_OWNERS: ContextVar[set[Graph] | None] = ContextVar("capture_owners", default=None)


def record_owner(owner: Graph) -> None:
    """Associate engine buffer access with the active CUDA capture."""
    owners = _OWNERS.get()
    if owners is not None:
        if owner.released:
            raise GraphError(f"cannot capture released graph {owner.name!r}")
        owners.add(owner)


def capture_in_progress() -> bool:
    """Whether this context is capturing; not a cross-thread interlock."""
    return _OWNERS.get() is not None


class CapturedTick:
    """A recorded tick, retired when any of its buffer owners releases."""

    __slots__ = ("graph", "stream", "_owners", "__weakref__")

    def __init__(
        self, graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream, *, owners: Sequence[Graph]
    ) -> None:
        if not owners:
            raise GraphError(
                "captured tick has no buffer owner; pass owners=[graph, ...] "
                "when capturing tensors fetched beforehand"
            )
        self.graph = graph
        self.stream = stream
        self._owners = tuple(owners)
        for owner in self._owners:
            owner.register_capture(self)

    def replay(self) -> None:
        for owner in self._owners:
            if owner.released:
                raise GraphError(f"captured tick cannot replay: graph {owner.name!r} is released")
            owner.track_capture()
        self.graph.replay()


def capture_tick(
    fn: Callable[[], Any],
    *,
    device: torch.device | str | int | None = None,
    warmup: int = 3,
    owners: Sequence[Graph] = (),
) -> CapturedTick:
    """Warm ``fn`` up, then record one call into a CUDA graph.

    ``warmup`` eager calls run first on the capture stream (cuDNN/cuBLAS
    autotune, lazy warp module loads, allocator steady state — capture
    the stable kernel stream, not the cold one). No fallback: a failed
    capture poisons the CUDA context, so failure raises.

    Graphs accessed during warmup/recording are associated automatically.
    Pass ``owners`` for engine tensors fetched before calling this function:
    tensor-only operations cannot reveal which graph allocated them. A capture
    with no inferred or explicit owner raises ``GraphError``.
    Explicit owners add to the inferred set. Inference proves presence, not
    completeness: every graph supplying a pre-fetched buffer must be named in
    ``owners``, even when other graphs are inferred. Omissions cannot be
    detected and leave the recording unprotected when that graph releases.
    Releasing any owner synchronizes pending work and retires the recording;
    subsequent ``replay()`` raises ``GraphError``.

    Capture, replay and release are not thread-safe. The caller must serialize
    them with other graph operations across all threads, using the same lock
    when calls can originate from different threads. The release-during-capture
    guard checks only the current context (normally thread-local): it detects
    reentrant release inside this capture, but does not protect against release
    from another thread. The guard is not a substitute for the caller's lock.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("capture_tick requires CUDA")
    torch_stream = torch.cuda.Stream(device=device)

    def warp_scope() -> contextlib.AbstractContextManager[Any]:
        try:
            import warp as wp

            return wp.ScopedStream(wp.stream_from_torch(torch_stream))
        except Exception:
            # warp absent or uninitialized (no warp kernels in this graph
            # — initialization happens when a warp-using node builds); a
            # graph WITH warp kernels always has warp live here
            return contextlib.nullcontext()

    buffer_owners: set[Graph] = set()
    token = _OWNERS.set(buffer_owners)
    try:
        for owner in owners:
            record_owner(owner)
        torch_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(torch_stream), warp_scope():
            for _ in range(warmup):
                fn()
        torch.cuda.current_stream().wait_stream(torch_stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with warp_scope(), torch.cuda.graph(graph, stream=torch_stream):
            fn()
        return CapturedTick(graph, torch_stream, owners=tuple(buffer_owners))
    finally:
        _OWNERS.reset(token)
