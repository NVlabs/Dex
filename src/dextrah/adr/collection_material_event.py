"""Material randomization for a rigid object collection.

Isaac Lab's ``randomize_rigid_body_material`` takes a rigid object or an articulation and
refuses a collection, which is what a clutter task's objects are. This term draws the
friction and restitution of every shape of every object of the reset envs from the ranges
it is called with, so it follows the ranges the ADR stepper writes into it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp
from isaaclab.assets import BaseRigidObjectCollection
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils import math as math_utils

from dextrah.adr.material_event import MaterialRange
from dextrah.physics.backend import PhysicsBackend

if TYPE_CHECKING:
    from dextrah.envs.dex_program_env import DexProgramEnv


def collection_view_ids(env_ids: torch.Tensor, num_envs: int, num_bodies: int) -> torch.Tensor:
    """The PhysX view rows of every body of ``env_ids``, flat.

    A collection's view is body-major: body ``b`` of env ``e`` is row ``b * num_envs + e``
    (``RigidObjectCollection.reshape_view_to_data_2d``).
    """
    bodies = torch.arange(num_bodies, dtype=torch.long, device=env_ids.device)
    return (bodies[None, :] * num_envs + env_ids.long()[:, None]).reshape(-1)


class CurrentRangeCollectionMaterial(ManagerTermBase):
    """Draw the friction and restitution of a rigid object collection's shapes from the ranges
    it is called with, as ``CurrentRangeRigidBodyMaterial`` does for one rigid body.

    PhysX holds at most 64000 distinct materials, so there the shapes draw from
    ``num_buckets`` materials sampled from the ranges, re-sampled when the ranges change.
    Newton has one friction coefficient per shape: it draws ``static_friction_range`` and
    the restitution per shape and ignores ``dynamic_friction_range`` and ``num_buckets``.
    """

    def __init__(self, cfg: EventTermCfg, env: DexProgramEnv) -> None:
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self.asset = env.scene[asset_cfg.name]
        if not isinstance(self.asset, BaseRigidObjectCollection):
            raise ValueError(
                f"CurrentRangeCollectionMaterial needs a rigid object collection; "
                f"{asset_cfg.name!r} is a {type(self.asset).__name__}"
            )
        backend = env.physics_backend
        if backend is PhysicsBackend.NEWTON:
            self._randomize = self._randomize_newton
        elif backend is PhysicsBackend.PHYSX:
            self._randomize = self._randomize_physx
        else:
            raise ValueError(f"CurrentRangeCollectionMaterial does not support {backend!r}")
        self._sim = env.sim
        self._buckets: torch.Tensor | None = None
        self._bucket_ranges: (
            tuple[MaterialRange, MaterialRange, MaterialRange, int, bool] | None
        ) = None

    def __call__(
        self,
        env: DexProgramEnv,
        env_ids: torch.Tensor | None,
        static_friction_range: MaterialRange,
        dynamic_friction_range: MaterialRange,
        restitution_range: MaterialRange,
        num_buckets: int,
        asset_cfg: SceneEntityCfg,
        make_consistent: bool = False,
    ) -> None:
        body_ids = asset_cfg.body_ids
        if body_ids != slice(None) and sorted(body_ids) != list(range(self.asset.num_bodies)):
            raise ValueError(
                "CurrentRangeCollectionMaterial randomizes every object of the collection; "
                f"asset_cfg selects bodies {body_ids}"
            )
        if env_ids is None:
            env_ids = torch.arange(env.scene.num_envs, dtype=torch.int32)
        self._randomize(
            env_ids,
            tuple(static_friction_range),
            tuple(dynamic_friction_range),
            tuple(restitution_range),
            num_buckets,
            make_consistent,
        )

    def _randomize_physx(
        self,
        env_ids: torch.Tensor,
        static_friction_range: MaterialRange,
        dynamic_friction_range: MaterialRange,
        restitution_range: MaterialRange,
        num_buckets: int,
        make_consistent: bool,
    ) -> None:
        ranges = (
            static_friction_range,
            dynamic_friction_range,
            restitution_range,
            num_buckets,
            make_consistent,
        )
        if ranges != self._bucket_ranges:
            bounds = torch.tensor(ranges[:3], device="cpu")
            buckets = math_utils.sample_uniform(
                bounds[:, 0], bounds[:, 1], (num_buckets, 3), device="cpu"
            )
            if make_consistent:
                buckets[:, 1] = torch.min(buckets[:, 0], buckets[:, 1])
            self._buckets, self._bucket_ranges = buckets, ranges
        view = self.asset.root_view
        view_ids = collection_view_ids(
            env_ids.cpu(), self.asset.num_instances, self.asset.num_bodies
        )
        bucket_ids = torch.randint(0, num_buckets, (len(view_ids), view.max_shapes), device="cpu")
        materials = wp.to_torch(view.get_material_properties())
        materials[view_ids] = self._buckets[bucket_ids]
        view.set_material_properties(
            wp.from_torch(materials, dtype=wp.float32),
            wp.from_torch(view_ids.to(torch.int32), dtype=wp.int32),
        )

    def _randomize_newton(
        self,
        env_ids: torch.Tensor,
        static_friction_range: MaterialRange,
        dynamic_friction_range: MaterialRange,
        restitution_range: MaterialRange,
        num_buckets: int,
        make_consistent: bool,
    ) -> None:
        from newton import ModelFlags

        manager = self._sim.backend_manager
        model = manager.backend.model
        view = self.asset.root_view
        for attribute, (low, high) in (
            ("shape_material_mu", static_friction_range),
            ("shape_material_restitution", restitution_range),
        ):
            # (num_envs, ...): every shape of every object of an env.
            array = view.get_attribute(attribute, model)
            values = wp.to_torch(array)
            rows = env_ids.to(values.device, torch.long)
            values[rows] = math_utils.sample_uniform(
                low, high, (len(rows), *values.shape[1:]), device=values.device
            )
            # The array is the model's own storage only where one pointer and regular strides
            # reach every object's shapes; with another body between the objects it is a copy,
            # and writing it back is what reaches the model. On the model's own storage the
            # write-back does nothing.
            view.set_attribute(attribute, model, array)
        manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
