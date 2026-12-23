"""Live ADR material ranges reach the installed Newton randomizer's arrays."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp

pytest.importorskip("isaaclab")

from isaaclab.managers import EventManager
from isaaclab_newton.assets import RigidObject

from dextrah.adr.events import refresh_adr_events
from dextrah.envs.program_env_cfg import ProgramEnvCfg, assemble_runtime_cfg
from tests.program.newton_capacity import resolve_stated


class _MaterialView:
    def __init__(self, model: SimpleNamespace) -> None:
        self.model = model
        self.values = {
            "shape_material_mu": torch.zeros(2, 1, 3),
            "shape_material_restitution": torch.zeros(2, 1, 3),
        }

    def get_attribute(self, name: str, model: SimpleNamespace) -> wp.array:
        assert model is self.model
        return wp.from_torch(self.values[name])


class _MaterialAsset(RigidObject):
    def __init__(self, view: _MaterialView) -> None:
        self._root_view = view

    @property
    def num_bodies(self) -> int:
        return 1

    @property
    def body_names(self) -> list[str]:
        return ["body"]

    def find_bodies(
        self, name_keys: str | list[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        return [0], self.body_names

    def close(self) -> None:
        pass


class _Scene(dict[str, _MaterialAsset]):
    num_envs = 2


@pytest.fixture(params=["kuka", "rizon"])
def task_type(request: pytest.FixtureRequest) -> type[ProgramEnvCfg]:
    if request.param == "kuka":
        from dextrah.envs.kuka_allegro.lift.program_env_cfg import (
            DextrahKukaAllegroLiftProgramEnvCfg,
        )

        return DextrahKukaAllegroLiftProgramEnvCfg
    from dextrah.envs.rizon_sharpa.lift.program_env_cfg import DextrahRizonSharpaLiftProgramEnvCfg

    return DextrahRizonSharpaLiftProgramEnvCfg


@pytest.mark.parametrize("term_name", ["robot_physics_material", "object_physics_material"])
def test_newton_material_arrays_follow_changed_event_ranges(
    task_type: type[ProgramEnvCfg], term_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = resolve_stated(task_type(), "newton_mjwarp")
    assemble_runtime_cfg(cfg)
    term = getattr(cfg.events, term_name)
    term.params["static_friction_range"] = (0.25, 0.25)
    term.params["restitution_range"] = (0.2, 0.2)
    model = SimpleNamespace()
    view = _MaterialView(model)
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        sim=SimpleNamespace(
            cfg=cfg.sim,
            backend_manager=SimpleNamespace(
                backend=SimpleNamespace(model=model),
                add_model_change=lambda change: None,
                shares_materials=False,
            ),
            is_playing=lambda: True,
        ),
        scene=_Scene({term.params["asset_cfg"].name: _MaterialAsset(view)}),
    )
    manager = EventManager({term_name: term}, env)
    env_ids = torch.arange(env.num_envs, dtype=torch.int32)
    for friction, restitution in ((0.25, 0.2), (0.75, 0.6)):
        live_term = manager.get_term_cfg(term_name)
        live_term.params["static_friction_range"] = (friction, friction)
        live_term.params["restitution_range"] = (restitution, restitution)
        refresh_adr_events(env, manager, env_ids)
        torch.testing.assert_close(
            view.values["shape_material_mu"], torch.full((2, 1, 3), friction)
        )
        torch.testing.assert_close(
            view.values["shape_material_restitution"], torch.full((2, 1, 3), restitution)
        )
