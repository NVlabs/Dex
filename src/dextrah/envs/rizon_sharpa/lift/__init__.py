"""Rizon4s-Sharpa lift task family on the env-program engine.

The RS member of the lift family (``src/dextrah/tasks/lift.py``),
beside ``src/dextrah/envs/kuka_allegro/lift/``: the teacher and its vision students.
"""

from . import agents
from .program_env_cfg import (
    DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg,
    DextrahRizonSharpaLiftDistillProgramEnvCfg,
    DextrahRizonSharpaLiftProgramEnvCfg,
)

__all__ = [
    "DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg",
    "DextrahRizonSharpaLiftDistillProgramEnvCfg",
    "DextrahRizonSharpaLiftProgramEnvCfg",
    "agents",
]
