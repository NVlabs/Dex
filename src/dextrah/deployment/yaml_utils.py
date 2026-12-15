"""Safe YAML loading for deployment artifacts."""

from __future__ import annotations

from typing import Any

import yaml

_PYTHON_TUPLE_TAG = "tag:yaml.org,2002:python/tuple"


class _TupleSafeLoader(yaml.SafeLoader):
    pass


def _construct_python_tuple(loader: yaml.SafeLoader, node: yaml.SequenceNode) -> tuple[Any, ...]:
    return tuple(loader.construct_sequence(node, deep=True))


_TupleSafeLoader.add_constructor(_PYTHON_TUPLE_TAG, _construct_python_tuple)


def load_yaml_config(path: str) -> dict[str, Any]:
    """Load a config while accepting dex-rl's legacy Python tuple tag.

    The legacy snapshot writer used ``yaml.dump`` and therefore emitted
    ``!!python/tuple`` for tuple-valued config fields. Register only that
    primitive constructor instead of enabling PyYAML's broader Python tag
    support.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.load(f, Loader=_TupleSafeLoader)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"YAML config {path} must contain a top-level mapping, got {type(cfg).__name__}"
        )
    return cfg
