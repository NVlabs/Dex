"""The shared train/play program env-cfg validation."""

import pytest

from dextrah.compat.isaaclab_cfg import configclass
from dextrah.envs import finalize_env_cfg
from dextrah.envs.program_env_cfg import ProgramEnvCfg


@configclass
class _ProgramCfg(ProgramEnvCfg):
    """A bare program cfg: the dispatch reads only its type."""

    num_adr_increments: int = 50

    def build_program(self, env):
        raise AssertionError("dispatch must not build the program")


class _DuckProgramCfg:
    """Has a program cfg's shape (build_program) without being a ProgramEnvCfg."""

    def build_program(self, env):
        raise AssertionError("dispatch must not build the program")


class TestFinalizeEnvCfg:
    def test_program_cfg_is_a_no_op(self):
        finalize_env_cfg(_ProgramCfg())

    def test_program_family_is_the_type_not_the_shape(self):
        # the program family is selected by isinstance(ProgramEnvCfg), not
        # by duck typing: a build_program method alone is not a program cfg
        with pytest.raises(TypeError, match="unknown env cfg type"):
            finalize_env_cfg(_DuckProgramCfg())

    def test_unknown_cfg_raises(self):
        with pytest.raises(TypeError, match="unknown env cfg type"):
            finalize_env_cfg(object())
