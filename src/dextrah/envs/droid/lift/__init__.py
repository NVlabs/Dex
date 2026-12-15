"""Droid FR3 lift task family on the env-program engine: the teacher and its stereo student
(``src/dextrah/tasks/droid_lift.py``)."""

from . import agents
from .program_env_cfg import (
    DextrahDroidLiftDistillProgramEnvCfg,
    DextrahDroidLiftProgramEnvCfg,
)

__all__ = [
    "DextrahDroidLiftDistillProgramEnvCfg",
    "DextrahDroidLiftProgramEnvCfg",
    "agents",
]
