"""The program articulation node publishes only channels it fills: joint state, the measured joint
torques and the env origins; a single-arm profile has no wrist-wrench channel."""

import inspect

import pytest

from dextrah.envs.kuka_allegro.lift.program_env_cfg import DextrahKukaAllegroLiftProgramEnvCfg
from tests.program.conftest import fake_env_for


def _lift_program():
    env = fake_env_for(DextrahKukaAllegroLiftProgramEnvCfg(), num_envs=4)
    return env.cfg.build_program(env)


def test_the_articulation_node_has_no_wrist_force_output():
    node = _lift_program().graph.nodes["articulation"]
    with pytest.raises(AttributeError):
        node.hand_forces
    assert "hand_forces" not in vars(node)
    # the body resolution ran at setup, so the class source is the place to look for it
    source = inspect.getsource(type(node))
    assert "hand_forces" not in source
    assert "_left_hand_bodies" not in source and "_right_hand_bodies" not in source


def test_program_cfgs_carry_no_urdf_to_usd_body_map():
    # the program articulation node resolves nothing by USD body name, so the
    # program cfgs declare no map for it
    assert not hasattr(DextrahKukaAllegroLiftProgramEnvCfg(), "urdf_to_usd_body")
