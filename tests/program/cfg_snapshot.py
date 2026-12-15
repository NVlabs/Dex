"""The three KA lift program cfg classes the cfg and ADR tests run over."""

from __future__ import annotations

import dextrah.envs  # noqa: F401  (registers the task cfgs' import side effects)
from dextrah.envs.kuka_allegro.lift.program_env_cfg import (
    DextrahKukaAllegroLiftDistillProgramEnvCfg,
    DextrahKukaAllegroLiftPoseProgramEnvCfg,
    DextrahKukaAllegroLiftProgramEnvCfg,
)

CFG_CLASSES = (
    DextrahKukaAllegroLiftProgramEnvCfg,
    DextrahKukaAllegroLiftPoseProgramEnvCfg,
    DextrahKukaAllegroLiftDistillProgramEnvCfg,
)
