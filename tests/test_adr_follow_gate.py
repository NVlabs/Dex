"""ADR follow mode honours enable_adr / enable_adr_advancement: with either off the level stays at
starting_adr_increments whatever the track fraction says (a DR-off comparison run, a student pinned to
its teacher's level by pin_env_adr_to_teacher)."""

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg, adr_boundary
from dextrah.physics.backend import PhysicsBackend

N = 2


class _Info:
    num_envs = N
    device = "cpu"


class _Cfg:
    adr_cfg_dict = {"num_increments": 50}
    adr_custom_cfg_dict = {}
    num_adr_increments = 50
    success_for_adr = 0.4
    min_steps_for_dr_change = 0

    def __init__(self, *, enable_adr: bool, advancement: bool, starting: int):
        self.enable_adr = enable_adr
        self.enable_adr_advancement = advancement
        self.starting_adr_increments = starting


class _Env:
    event_manager = None
    num_envs = N
    device = "cpu"
    physics_backend = PhysicsBackend.PHYSX

    def __init__(self, cfg):
        self.cfg = cfg


def _node(cfg):
    with build("g", info=_Info()):
        frac = external("frac", shape=())
        node = ADRStepperNodeCfg(follow_span=1.0, **adr_boundary(cfg)).make(
            _Env(cfg), mean_success=None, follow_fraction=frac
        )
    frac.set(torch.tensor(1.0))
    return node


def test_follow_mode_moves_the_level_with_the_track_when_both_flags_are_on():
    node = _node(_Cfg(enable_adr=True, advancement=True, starting=0))
    node.reset()
    assert float(node.adr_level) == 50.0 and int(node.local_increment) == 50


@pytest.mark.parametrize("enable_adr, advancement", [(False, True), (True, False), (False, False)])
def test_follow_mode_holds_the_starting_level_when_a_flag_is_off(enable_adr, advancement):
    node = _node(_Cfg(enable_adr=enable_adr, advancement=advancement, starting=7))
    node.reset()
    node.reset()
    assert float(node.adr_level) == 7.0 and int(node.local_increment) == 7
