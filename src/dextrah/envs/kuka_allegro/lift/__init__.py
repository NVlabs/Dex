"""Kuka-Allegro lift task family on the env-program engine.

The FIRST program-path task. Lives in its own module beside
src/dextrah/envs/kuka_allegro/cspace_reposing/, the Kuka-Allegro reposing task.
"""

from . import agents
from .program_env_cfg import (
    DextrahKukaAllegroLiftDistillDepthProgramEnvCfg,
    DextrahKukaAllegroLiftDistillProgramEnvCfg,
    DextrahKukaAllegroLiftDistillStateProgramEnvCfg,
    DextrahKukaAllegroLiftPoseProgramEnvCfg,
    DextrahKukaAllegroLiftProgramEnvCfg,
)

__all__ = [
    "DextrahKukaAllegroLiftProgramEnvCfg",
    "DextrahKukaAllegroLiftPoseProgramEnvCfg",
    "DextrahKukaAllegroLiftDistillProgramEnvCfg",
    "DextrahKukaAllegroLiftDistillStateProgramEnvCfg",
    "DextrahKukaAllegroLiftDistillDepthProgramEnvCfg",
    "agents",
]
