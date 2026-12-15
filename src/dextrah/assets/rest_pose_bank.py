"""Rest-pose bank: settled on-table object poses recorded offline and replayed
at spawn instead of a physics settle stage (format version 2).

File (``.npz``, plain string arrays, loads with ``allow_pickle=False``):
``format_version`` () int = 2; ``object_names`` (K,) str; ``object_index``
(M,) int32 into object_names; ``quat_xyzw`` (M, 4) float32 unit world
orientation with the table normal along +z (xyzw: Isaac Lab 3 ``root_quat_w``
layout, the program-wide convention in ``nodes/keypoint.py``);
``height_unit`` (M,) float32 = the object ORIGIN's height above the table TOP
at UNIT object scale (rest heights scale linearly with a uniform object scale;
the table slab does not scale, so the slab centre / root is the wrong
reference); ``scale`` (M,) float32 the object scale the row was recorded at;
``round`` (M,) int32 and ``source`` (M,) int32 into ``sources`` (S,) str for
provenance (``sources`` = the generator manifests, one JSON string per source
bank, kept across merges). Poses are canonical up to a yaw about the table
normal; the spawn draws that yaw.

Boundary contract: the bank validates on construction (shapes, unique names,
integer indices in range, finite unit quaternions within ``QUAT_NORM_TOL`` and
renormalized, finite heights, positive scales); ``tensors`` validates the
static library mapping ONCE; ``RestPoseTable.sample`` is the hot path and
trusts its indices (it is fed the env's own object index, validated by the
library, never user input).
"""

from __future__ import annotations

import json
import math
import os
from typing import Sequence

import numpy as np
import torch

from dextrah.geometry.transforms import quat_mul_xyzw

FORMAT_VERSION = 2
QUAT_NORM_TOL = 1e-3
CONVENTION_KEYS = ("quat", "height_ref", "format_version")


UNSPECIFIED_MANIFEST = '{"provenance": "unspecified"}'


def _int_array(values, what: str) -> np.ndarray:
    """Non-negative int32-representable indices, checked in the ORIGINAL
    dtype (a cast first would wrap 2**32 to 0)."""
    a = np.asarray(values)
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"RestPoseBank: {what} must be an integer array, got {a.dtype}")
    a = a.reshape(-1)
    if a.size and (int(a.min()) < 0 or int(a.max()) > np.iinfo(np.int32).max):
        raise ValueError(f"RestPoseBank: {what} must lie in [0, 2**31 - 1]")
    return a.astype(np.int32)


class RestPoseBank:
    def __init__(
        self,
        object_names: Sequence[str],
        object_index: np.ndarray,
        quat_xyzw: np.ndarray,
        height_unit: np.ndarray,
        *,
        scale: np.ndarray | None = None,
        round_index: np.ndarray | None = None,
        source: np.ndarray | None = None,
        sources: Sequence[str] = (),
    ) -> None:
        names = tuple(str(n) for n in object_names)
        if len(set(names)) != len(names) or any(not n for n in names):
            raise ValueError("RestPoseBank: object_names must be unique and non-empty")
        idx_raw = np.asarray(object_index)
        if not np.issubdtype(idx_raw.dtype, np.integer):
            raise ValueError(f"RestPoseBank: object_index must be integer, got {idx_raw.dtype}")
        idx = idx_raw.astype(np.int64).reshape(-1)
        q = np.asarray(quat_xyzw, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != 4:
            raise ValueError(f"RestPoseBank: quat_xyzw must be (M, 4), got {q.shape}")
        h = np.asarray(height_unit, dtype=np.float32).reshape(-1)
        m = idx.shape[0]
        if not (m == q.shape[0] == h.shape[0]):
            raise ValueError("RestPoseBank: object_index, quat_xyzw and height_unit lengths differ")
        if m and (idx.min() < 0 or idx.max() >= len(names)):
            raise ValueError("RestPoseBank: object_index out of range of object_names")
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(h)):
            raise ValueError("RestPoseBank: non-finite pose data")
        norm = np.linalg.norm(q, axis=-1)
        if m and np.any(np.abs(norm - 1.0) > QUAT_NORM_TOL):
            raise ValueError(f"RestPoseBank: quaternions must be unit within {QUAT_NORM_TOL}")
        q = q / np.maximum(norm, 1e-12)[:, None] if m else q
        sc = (
            np.ones(m, dtype=np.float32)
            if scale is None
            else np.asarray(scale, dtype=np.float32).reshape(-1)
        )
        rd = (
            np.zeros(m, dtype=np.int32) if round_index is None else _int_array(round_index, "round")
        )
        src = np.zeros(m, dtype=np.int32) if source is None else _int_array(source, "source")
        if not (sc.shape[0] == rd.shape[0] == src.shape[0] == m):
            raise ValueError("RestPoseBank: provenance arrays must match the row count")
        if m and (not np.all(np.isfinite(sc)) or sc.min() <= 0):
            raise ValueError("RestPoseBank: scale must be finite and positive")
        srcs = tuple(str(x) for x in sources)
        if m and not srcs:
            # rows without provenance get a REAL placeholder manifest, so a
            # later merge cannot let them inherit another bank's manifest
            srcs = (UNSPECIFIED_MANIFEST,)
        for x in srcs:
            try:
                if not isinstance(json.loads(x), dict):
                    raise ValueError
            except ValueError:
                raise ValueError(
                    "RestPoseBank: every source manifest must be a JSON object"
                ) from None
        if m and int(src.max()) >= len(srcs):
            raise ValueError("RestPoseBank: source index out of range of sources")
        order = np.argsort(idx, kind="stable")
        self.names = names
        self._idx = idx[order]
        self._quat = q[order]
        self._height = h[order]
        self._scale = sc[order]
        self._round = rd[order]
        self._source = src[order]
        self.sources = srcs
        counts = np.bincount(self._idx, minlength=len(names))
        self._offsets = np.concatenate([[0], np.cumsum(counts)])
        self.counts = counts

    @classmethod
    def load(cls, path: str) -> "RestPoseBank":
        with np.load(path, allow_pickle=False) as z:
            version = int(z["format_version"]) if "format_version" in z else 1
            if version != FORMAT_VERSION:
                raise ValueError(
                    f"RestPoseBank: {path} is format version {version}, "
                    f"expected {FORMAT_VERSION} (version 1 banks measured heights "
                    "from the table root and are not spawn-ready)"
                )
            return cls(
                list(z["object_names"]),
                z["object_index"],
                z["quat_xyzw"],
                z["height_unit"],
                scale=z["scale"],
                round_index=z["round"],
                source=z["source"],
                sources=list(z["sources"]),
            )

    def save(self, path: str) -> None:
        """Atomic: a reader never sees a partially written bank."""
        tmp = path + ".tmp.npz"
        np.savez(
            tmp,
            format_version=np.array(FORMAT_VERSION),
            object_names=np.array(self.names, dtype=str),
            object_index=self._idx.astype(np.int32),
            quat_xyzw=self._quat,
            height_unit=self._height,
            scale=self._scale,
            round=self._round,
            source=self._source,
            sources=np.array(self.sources, dtype=str),
        )
        os.replace(tmp, path)

    def merge(self, other: "RestPoseBank") -> "RestPoseBank":
        """Concatenate two banks (e.g. the VisDex and the peg library); a
        name present in both keeps both pose sets; provenance is kept. The
        geometry conventions recorded in the manifests (quaternion layout,
        height reference) must agree, or the merge is refused."""
        for key in CONVENTION_KEYS:
            mine = {m.get(key) for m in map(json.loads, self.sources) if key in m}
            theirs = {m.get(key) for m in map(json.loads, other.sources) if key in m}
            if len(mine | theirs) > 1:
                raise ValueError(
                    f"RestPoseBank.merge: manifests disagree on {key!r}: {sorted(map(str, mine | theirs))}"
                )
        names = list(self.names) + [n for n in other.names if n not in self.names]
        remap = np.array([names.index(n) for n in other.names], dtype=np.int64)
        return RestPoseBank(
            names,
            np.concatenate([self._idx, remap[other._idx]]),
            np.concatenate([self._quat, other._quat]),
            np.concatenate([self._height, other._height]),
            scale=np.concatenate([self._scale, other._scale]),
            round_index=np.concatenate([self._round, other._round]),
            source=np.concatenate([self._source, other._source + len(self.sources)]),
            sources=list(self.sources) + list(other.sources),
        )

    def manifest(self, source: int = 0) -> dict:
        return json.loads(self.sources[source]) if self.sources else {}

    def require(self, names: Sequence[str], min_poses: int = 1) -> None:
        """Fail loud when a library object has fewer than ``min_poses``."""
        if min_poses < 1:
            raise ValueError("RestPoseBank: min_poses must be >= 1")
        missing = [n for n in names if n not in self.names]
        if missing:
            raise ValueError(f"RestPoseBank: no poses for library objects {missing}")
        thin = [n for n in names if self.counts[self.names.index(n)] < min_poses]
        if thin:
            raise ValueError(f"RestPoseBank: fewer than {min_poses} poses for {thin}")

    def tensors(self, library_names: Sequence[str], device, min_poses: int = 1) -> "RestPoseTable":
        """Device tables indexed by LIBRARY object index (the env's order);
        the library mapping is validated here, once."""
        if len(set(library_names)) != len(library_names):
            raise ValueError("RestPoseBank: library_names must be unique")
        self.require(library_names, min_poses)
        bank_idx = [self.names.index(n) for n in library_names]
        starts = torch.tensor([self._offsets[b] for b in bank_idx], device=device)
        counts = torch.tensor([self.counts[b] for b in bank_idx], device=device)
        return RestPoseTable(
            torch.as_tensor(self._quat, device=device),
            torch.as_tensor(self._height, device=device),
            starts,
            counts,
        )


class RestPoseTable:
    """The bank on device: ``sample(object_index)`` -> (quat_xyzw (n, 4),
    height_unit (n,)) with a random yaw about +z applied. ``object_index`` is
    the env's LIBRARY index (validated upstream; hot path, no host sync)."""

    def __init__(
        self, quat: torch.Tensor, height: torch.Tensor, starts: torch.Tensor, counts: torch.Tensor
    ) -> None:
        if quat.ndim != 2 or quat.shape[1] != 4 or height.shape != (quat.shape[0],):
            raise ValueError("RestPoseTable: quat (M, 4) and height (M,) expected")
        if starts.shape != counts.shape or bool((counts < 1).any()):
            raise ValueError("RestPoseTable: every library object needs >= 1 pose")
        self.quat, self.height, self.starts, self.counts = quat, height, starts, counts
        self.num_objects = int(starts.shape[0])

    def sample(
        self, object_index: torch.Tensor, *, random_yaw: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx = object_index.reshape(-1).long().to(self.starts.device)
        n = idx.shape[0]
        pick = (
            self.starts[idx] + (torch.rand(n, device=idx.device) * self.counts[idx].float()).long()
        )
        pick = torch.minimum(pick, self.starts[idx] + self.counts[idx] - 1)
        q = self.quat[pick]
        h = self.height[pick]
        if random_yaw:
            yaw = torch.rand(n, device=idx.device) * (2.0 * math.pi)
            half = 0.5 * yaw
            qz = torch.stack(
                [torch.zeros_like(half), torch.zeros_like(half), torch.sin(half), torch.cos(half)],
                dim=-1,
            )
            q = quat_mul_xyzw(qz, q)
        return q, h
