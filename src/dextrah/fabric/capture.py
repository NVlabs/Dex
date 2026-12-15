"""Stream ownership for sequential FabricNode graph capture and replay."""

from threading import local

import torch

# Streams outlive environment replacement and explicit module reloads; no graph or tensor is cached.
if "_capture_streams" not in globals():
    _capture_streams = local()


def sequential_capture_stream(device: str | torch.device) -> torch.cuda.Stream:
    """Reuse a side stream per device/thread for graphs whose callers order replay.

    Sharing the stream can share BLAS workspace between captured graphs. Replays
    must remain ordered. This does not permit concurrent CUDA graph capture.
    """
    canonical_device = torch.cuda.current_stream(device).device
    streams: dict[torch.device, torch.cuda.Stream] = vars(_capture_streams).setdefault(
        "streams", {}
    )
    stream = streams.get(canonical_device)
    if stream is None:
        stream = torch.cuda.Stream(device=canonical_device)
        streams[canonical_device] = stream
    return stream
