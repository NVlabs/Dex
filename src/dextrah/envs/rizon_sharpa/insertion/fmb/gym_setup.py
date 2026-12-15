"""Kit-free program registration for rizon_sharpa/insertion/fmb.

The teacher and its BC stage train with the family's yamls (``insertion/agents/``), which
the five post-training flavours share; the students' yamls are this task's (``agents/``).
"""

from dextrah.assets.tree_paths import FMB_OBJECTS_TREE
from dextrah.assets.trees import TreeUse
from dextrah.envs.registration import (
    AgentKey,
    AgentYaml,
    TaskEntry,
    register_program_tasks,
)
from dextrah.envs.rizon_sharpa.common import RS_INSERTION_TREES, RS_TACTILE_TREES
from dextrah.envs.rizon_sharpa.insertion import agents as insertion_agents
from dextrah.envs.rizon_sharpa.insertion.fmb import agents

from .program_env_cfg import (
    DextrahRizonSharpaCspaceFMBBCProgramEnvCfg,
    DextrahRizonSharpaCspaceFMBContactPenaltiesBCProgramEnvCfg,
    DextrahRizonSharpaCspaceFMBContactPenaltiesProgramEnvCfg,
    DextrahRizonSharpaCspaceFMBDistillVisionProgramEnvCfg,
    DextrahRizonSharpaCspaceFMBDistillVisuotactileProgramEnvCfg,
    DextrahRizonSharpaCspaceFMBProgramEnvCfg,
)

# The insertion trees and the FMB board and peg with the peg's convex parts.
_TREES = {**RS_INSERTION_TREES, FMB_OBJECTS_TREE: TreeUse(robot=False)}
_VISUOTACTILE_TREES = {**_TREES, **RS_TACTILE_TREES}

TASKS = (
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-Program",
        DextrahRizonSharpaCspaceFMBContactPenaltiesProgramEnvCfg,
        AgentYaml(AgentKey.PPO, insertion_agents.__name__, "dex_rl_cspace_fmb_ppo_cfg.yaml"),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-FMB-Contact-Penalties-BC-Program",
        DextrahRizonSharpaCspaceFMBContactPenaltiesBCProgramEnvCfg,
        AgentYaml(
            AgentKey.DAGGER, insertion_agents.__name__, "dex_rl_cspace_fmb_dagger_bc_cfg.yaml"
        ),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-FMB-Program",
        DextrahRizonSharpaCspaceFMBProgramEnvCfg,
        AgentYaml(AgentKey.PPO, insertion_agents.__name__, "dex_rl_cspace_fmb_ppo_cfg.yaml"),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program",
        DextrahRizonSharpaCspaceFMBDistillVisionProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_cspace_fmb_distill_vision_cfg.yaml"),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program",
        DextrahRizonSharpaCspaceFMBDistillVisuotactileProgramEnvCfg,
        AgentYaml(
            AgentKey.DAGGER, agents.__name__, "dex_rl_cspace_fmb_distill_visuotactile_cfg.yaml"
        ),
        asset_trees=_VISUOTACTILE_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-FMB-BC-Program",
        DextrahRizonSharpaCspaceFMBBCProgramEnvCfg,
        AgentYaml(
            AgentKey.DAGGER, insertion_agents.__name__, "dex_rl_cspace_fmb_dagger_bc_cfg.yaml"
        ),
        asset_trees=_TREES,
    ),
)

register_program_tasks(TASKS)
