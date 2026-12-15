"""TypedDict fixtures whose requiredness markers are postponed annotations."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TypedDict

if sys.version_info >= (3, 11):
    from typing import NotRequired, Required
else:
    from typing_extensions import NotRequired, Required

from dex_tensors.engine import NodeCfg


class SparsePayload(TypedDict, total=False):
    name: Required[str]
    label: str


class DensePayload(TypedDict):
    name: str
    label: NotRequired[str]


class SparseChild(DensePayload, total=False):
    enabled: bool


class DenseChild(SparsePayload):
    enabled: NotRequired[bool]


@dataclass(kw_only=True)
class SparseCfg(NodeCfg):
    payload: SparsePayload


@dataclass(kw_only=True)
class DenseCfg(NodeCfg):
    payload: DensePayload


@dataclass(kw_only=True)
class SparseChildCfg(NodeCfg):
    payload: SparseChild


@dataclass(kw_only=True)
class DenseChildCfg(NodeCfg):
    payload: DenseChild
