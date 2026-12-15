"""Event terms whose randomization follows the live ADR ranges.

``DextrahADR.increase_ranges`` widens randomization by mutating the parameters
of the registered event terms. Isaac Lab's rigid-body material randomizers
cache Newton ranges or sample PhysX buckets in the term constructor, so a mutated
range would never reach the simulation. ``CurrentRangeRigidBodyMaterial``
rebuilds that randomizer whenever the ranges it is called with change and
reuses it for ordinary resets at the same ADR level.
"""

from __future__ import annotations

import isaaclab.envs.mdp as mdp
import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from dextrah.adr.ranges import is_adr_range

MaterialRange = tuple[float, float]
MaterialRangeSignature = tuple[MaterialRange, MaterialRange, MaterialRange, int, bool]


def _validated_material_range(value: object, name: str) -> MaterialRange:
    # Any ADR range the env cfgs accept: an initial range Hydra overrode is a
    # list, and no ADR stepper rewrites it before the first reset.
    if not is_adr_range(value):
        raise ValueError(f"{name}={value!r} must be a (lower, upper) pair of finite numbers")
    lower, upper = float(value[0]), float(value[1])
    if lower > upper:
        raise ValueError(f"{name} lower bound exceeds its upper bound")
    return (lower, upper)


def material_range_signature(
    *,
    static_friction_range: MaterialRange,
    dynamic_friction_range: MaterialRange,
    restitution_range: MaterialRange,
    num_buckets: int,
    make_consistent: bool,
) -> MaterialRangeSignature:
    """Return the validated parameters that identify one material randomizer."""
    if isinstance(num_buckets, bool) or not isinstance(num_buckets, int) or num_buckets <= 0:
        raise ValueError("num_buckets must be a positive integer")
    if not isinstance(make_consistent, bool):
        raise ValueError("make_consistent must be a bool")
    return (
        _validated_material_range(static_friction_range, "static_friction_range"),
        _validated_material_range(dynamic_friction_range, "dynamic_friction_range"),
        _validated_material_range(restitution_range, "restitution_range"),
        num_buckets,
        make_consistent,
    )


class CurrentRangeRigidBodyMaterial(ManagerTermBase):
    """Delegate to Isaac's material randomizer, rebuilt whenever its ranges change."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._delegate_signature: MaterialRangeSignature | None = None
        self._delegate: ManagerTermBase | None = None

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        static_friction_range: MaterialRange,
        dynamic_friction_range: MaterialRange,
        restitution_range: MaterialRange,
        num_buckets: int,
        asset_cfg: SceneEntityCfg,
        make_consistent: bool = False,
    ) -> None:
        signature = material_range_signature(
            static_friction_range=static_friction_range,
            dynamic_friction_range=dynamic_friction_range,
            restitution_range=restitution_range,
            num_buckets=num_buckets,
            make_consistent=make_consistent,
        )
        if signature != self._delegate_signature:
            delegate_cfg = EventTermCfg(
                func=mdp.randomize_rigid_body_material,
                mode=self.cfg.mode,
                params={
                    "static_friction_range": signature[0],
                    "dynamic_friction_range": signature[1],
                    "restitution_range": signature[2],
                    "num_buckets": signature[3],
                    "asset_cfg": asset_cfg,
                    "make_consistent": signature[4],
                },
            )
            delegate = mdp.randomize_rigid_body_material(delegate_cfg, env)
            if not isinstance(delegate, ManagerTermBase):
                raise TypeError("Isaac's material randomizer did not construct a manager term")
            self._delegate = delegate
            self._delegate_signature = signature
        if self._delegate is None:
            raise RuntimeError("material randomizer delegate was not constructed")
        normalized_env_ids = None
        if env_ids is not None:
            normalized_env_ids = env_ids.to(device="cpu", dtype=torch.int32)
        self._delegate(
            env,
            normalized_env_ids,
            static_friction_range=signature[0],
            dynamic_friction_range=signature[1],
            restitution_range=signature[2],
            num_buckets=signature[3],
            asset_cfg=asset_cfg,
            make_consistent=signature[4],
        )
