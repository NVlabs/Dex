"""A CPU ``DexProgramEnv`` whose Isaac Lab shell is replaced; node, engine and ADR are real.

Shared by the program ADR checkpoint tests and the env hardening tests, so
both exercise the one fake.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from dex_tensors.engine import (
    IdempotentStatefulNode,
    NodeCfg,
    OutTensor,
    build,
    external,
)

from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg, adr_boundary
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import CurriculumTrack
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs

NUM_ADR_INCREMENTS = 50


class EventManager:
    """What the ADR stepper's curriculum refresh (``refresh_adr_events``) reads: one
    active reset term, ``material``, whose calls are counted."""

    active_terms = {"reset": ["material"]}

    def __init__(self) -> None:
        self.term = SimpleNamespace(params={"friction": (1.0, 1.0)}, func=self._apply_material)
        self.reset_count = 0
        self.term_calls = 0

    def get_term_cfg(self, name: str) -> SimpleNamespace:
        assert name == "material"
        return self.term

    def reset(self, env_ids: torch.Tensor) -> None:
        assert env_ids.dtype == torch.int32
        self.reset_count += 1

    def _apply_material(
        self, env: object, env_ids: torch.Tensor, friction: tuple[float, float]
    ) -> None:
        assert env_ids.dtype == torch.int32
        self.term_calls += 1


class FakeTrackNode(IdempotentStatefulNode, CurriculumTrack):
    """Stand-in curriculum track: a stateful graph node carrying the
    ``CurriculumTrack`` marker, whose get_state / set_state blob the env hooks
    must carry under its node name."""

    def __init__(self, cfg: "FakeTrackCfg") -> None:
        self.blob = {"level": cfg.level, "steps_since_change": 1, "success_ema": 0.2}
        self.applied = None
        self.level = OutTensor()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.level = torch.tensor(float(self.blob["level"]))

    def get_state(self) -> dict:
        return dict(self.blob)

    def set_state(self, blob: dict) -> None:
        self.applied = blob


@dataclass(kw_only=True)
class FakeTrackCfg(NodeCfg):
    class_type = FakeTrackNode
    level: int = 3


class UnmarkedStatefulNode(IdempotentStatefulNode):
    """A stateful node with the track's state surface but no marker: never a
    curriculum track, whatever it is named."""

    def __init__(self, cfg: "UnmarkedStatefulCfg") -> None:
        self.level = OutTensor()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.level = torch.tensor(0.0)

    def get_state(self) -> dict:
        raise AssertionError("an unmarked node is not a curriculum track")

    def set_state(self, blob: dict) -> None:
        raise AssertionError("an unmarked node is not a curriculum track")


@dataclass(kw_only=True)
class UnmarkedStatefulCfg(NodeCfg):
    class_type = UnmarkedStatefulNode


class CPUProgramEnv(DexProgramEnv):
    """Only the Isaac Lab scene shell is replaced; node and ADR are real.

    Built closed (``_is_closed=True``), as ``DexProgramEnv.__init__`` leaves an
    env before ``DirectRLEnv.__init__`` opens it; a test that exercises
    ``close()`` opens it by hand. The build-time dry cycle is not run here —
    a test calls ``_dry_cycle()`` itself, on a program of its choosing.
    ``track_level`` adds a curriculum track at that level, named ``track_name``;
    ``unmarked_name`` adds a stateful node without the track marker under that name.
    """

    def __init__(
        self,
        level: int = 0,
        *,
        with_stepper: bool = True,
        min_steps: int = 2,
        track_level: int | None = None,
        track_name: str = "difficulty_track",
        unmarked_name: str | None = None,
    ) -> None:
        self._is_closed = True
        self.cfg = SimpleNamespace(
            starting_adr_increments=level,
            num_adr_increments=NUM_ADR_INCREMENTS,
            adr_cfg_dict={
                "num_increments": NUM_ADR_INCREMENTS,
                "material": {"friction": (0.0, 3.0)},
            },
            adr_custom_cfg_dict={"reward": {"weight": (1.0, 2.0)}},
            enable_adr=True,
            enable_adr_advancement=True,
            success_for_adr=0.8,
            min_steps_for_dr_change=min_steps,
            # What _dry_cycle() reads: the zero action's width and the
            # apply_action repeats of the warm-up.
            action_space=3,
            decimation=2,
            obs_layouts=lambda: RoleObs(
                policy=ObsLayout("adr_fake_policy", (ObsPart("success", 1),))
            ),
        )
        # What DexProgramEnv.__init__ reads from the cfg's physics leaf.
        self.physics_backend = PhysicsBackend.PHYSX
        self._newton_solver = None
        self._newton_steps_seen = 0
        self.event_manager = EventManager()
        with build("adr_test", info=SimpleNamespace(device="cpu")) as graph:
            self.success = external("success", shape=())
            if with_stepper:
                self.stepper = ADRStepperNodeCfg(**adr_boundary(self.cfg)).make(
                    self, mean_success=self.success, name="adr_stepper"
                )
            if track_level is not None:
                self.track = FakeTrackCfg(level=track_level).make(name=track_name)
            if unmarked_name is not None:
                UnmarkedStatefulCfg().make(name=unmarked_name)
        self.success.set(torch.tensor(0.0))
        self.program = graph.program()

    @property
    def num_envs(self) -> int:
        return 2

    @property
    def device(self) -> str:
        return "cpu"
