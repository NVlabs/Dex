"""Kit-free program registration for kuka_allegro/insertion/fmb."""

from dextrah.assets.tree_paths import (
    DISTILLATION_TEXTURES_TREE,
    FMB_OBJECTS_TREE,
    SCENE_OBJECTS_TREE,
)
from dextrah.assets.trees import TreeUse
from dextrah.envs.kuka_allegro.common import KA_ROBOT_TREES
from dextrah.envs.registration import AgentKey, AgentYaml, TaskEntry, register_program_tasks

from . import agents
from .program_env_cfg import (
    DextrahKukaAllegroCspaceFMBBCProgramEnvCfg,
    DextrahKukaAllegroCspaceFMBDistillVisionProgramEnvCfg,
    DextrahKukaAllegroCspaceFMBProgramEnvCfg,
)

# The table, the FMB board and peg with the peg's convex parts, and the textures tree Newton
# Warp paints the clone-plan peg from.
_TREES = {
    **KA_ROBOT_TREES,
    SCENE_OBJECTS_TREE: TreeUse(robot=False),
    FMB_OBJECTS_TREE: TreeUse(robot=False),
    DISTILLATION_TEXTURES_TREE: TreeUse(robot=False),
}

TASKS = (
    TaskEntry(
        "Dextrah-KukaAllegro-Cspace-FMB-Program",
        DextrahKukaAllegroCspaceFMBProgramEnvCfg,
        AgentYaml(AgentKey.PPO, agents.__name__, "dex_rl_insertion_ppo_cfg.yaml"),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-KukaAllegro-Cspace-FMB-BC-Program",
        DextrahKukaAllegroCspaceFMBBCProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_cspace_fmb_dagger_bc_cfg.yaml"),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-KukaAllegro-Cspace-FMB-Distill-Vision-Program",
        DextrahKukaAllegroCspaceFMBDistillVisionProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_cspace_fmb_distill_vision_cfg.yaml"),
        asset_trees=_TREES,
    ),
)

register_program_tasks(TASKS)
