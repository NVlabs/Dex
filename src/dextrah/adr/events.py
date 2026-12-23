"""The program env's ADR event helpers, importable without Isaac Lab.

The explicit curriculum refresh, independent of episode-reset throttling; the
material term's live func, how to tell it and Isaac Lab's material randomizer
apart, and which ranges are materials (their shape is defined in
``dextrah.adr.ranges``). The program env cfg builds on Kit-free robot
hosts, so these live in this Kit-free leaf and not in
``dextrah.adr.material_event``, which imports Isaac Lab.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from torch import Tensor

from dextrah.adr.ranges import is_adr_range
from dextrah.compat._isaaclab_stubs import stub_callable

if TYPE_CHECKING:
    from isaaclab.envs import DirectRLEnv
    from isaaclab.managers import EventManager

# A material term's event func, as an import path: Isaac Lab's EventManager
# resolves it when the env builds, and a host that builds none (the Kit-free
# robot process) never imports dextrah.adr.material_event, which imports Isaac Lab,
# so the cfg is the same on every host.
CURRENT_RANGE_MATERIAL = "dextrah.adr.material_event:CurrentRangeRigidBodyMaterial"
# The material term of a rigid object collection, which Isaac Lab's randomizer refuses; an
# import path for the same reason.
COLLECTION_MATERIAL = "dextrah.adr.collection_material_event:CurrentRangeCollectionMaterial"
ISAAC_MATERIAL_RANDOMIZER = "randomize_rigid_body_material"
# Where that randomizer comes from: Isaac Lab defines it in mdp.events and
# re-exports it from mdp; without Isaac Lab, the compat stub mints it, a new
# callable on every attribute access, so it is told by module and name.
_ISAAC_MATERIAL_MODULES = frozenset(
    {"isaaclab.envs.mdp", "isaaclab.envs.mdp.events", stub_callable.__module__}
)
# Each material range param's upper limit: friction is unbounded, restitution
# a fraction (every bound is also >= 0).
_MATERIAL_RANGE_CEILINGS = {
    "static_friction_range": math.inf,
    "dynamic_friction_range": math.inf,
    "restitution_range": 1.0,
}


def is_isaac_material_randomizer(func: str | Callable[..., object]) -> bool:
    """Whether an event term's func is Isaac Lab's rigid-body material randomizer.

    That randomizer samples its materials once, at construction, and never reads
    the ranges the ADR stepper writes into its term; ``CURRENT_RANGE_MATERIAL``
    does. ``func`` is a ``"<module>:<name>"`` import path or any callable Isaac
    Lab accepts; a nameless one (a ``functools.partial``) is not the randomizer.

    Raises:
        ValueError: ``func`` is a string without the ``:`` Isaac Lab resolves by.
    """
    if isinstance(func, str):
        module, colon, name = func.rpartition(":")
        if not colon:
            raise ValueError(f"event func {func!r} is not a '<module>:<name>' import path")
    else:
        module, name = getattr(func, "__module__", None), getattr(func, "__name__", None)
    return name == ISAAC_MATERIAL_RANDOMIZER and module in _ISAAC_MATERIAL_MODULES


def samples_material_ranges(func: str | Callable[..., object]) -> bool:
    """Whether an event term's func samples the material ranges (``material_range_problems``):
    Isaac Lab's randomizer, which the program env runs as ``CURRENT_RANGE_MATERIAL``, or a
    collection's ``COLLECTION_MATERIAL``."""
    return func == COLLECTION_MATERIAL or is_isaac_material_randomizer(func)


def material_range_problems(label: str, ranges: Mapping[str, object]) -> list[str]:
    """Each material range in ``ranges`` that is no material.

    A material term samples whatever range the ADR stepper interpolates, so both
    ends must be a material: ordered, friction >= 0, restitution in [0, 1]. A
    value that is no range at all is the caller's to report.
    """
    problems = []
    for param, ceiling in _MATERIAL_RANGE_CEILINGS.items():
        value = ranges[param] if param in ranges else None
        if is_adr_range(value) and not 0.0 <= value[0] <= value[1] <= ceiling:
            problems.append(
                f"{label}[{param!r}]={tuple(value)!r}: a material range must "
                f"satisfy 0 <= lower <= upper <= {ceiling}"
            )
    return problems


def refresh_adr_events(env: DirectRLEnv, manager: EventManager, env_ids: Tensor) -> None:
    """Apply the new curriculum's reset terms to every selected environment.

    Episode resets retain EventManager's per-environment dwell bookkeeping.
    A curriculum change is an additional, immediate refresh: calling ``reset``
    alone does not clear that bookkeeping, and a synthetic step count can
    suppress future episode events. Use the resolved public term configuration
    instead. This runs after environment initialization, when class terms and
    scene references have been resolved by EventManager.
    """
    manager.reset(env_ids=env_ids)
    for name in manager.active_terms.get("reset", []):
        term = manager.get_term_cfg(name)
        term.func(env, env_ids, **term.params)
