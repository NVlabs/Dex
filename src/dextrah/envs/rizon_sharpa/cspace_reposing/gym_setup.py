"""Kit-free program registration for rizon_sharpa/cspace_reposing."""

from dextrah.assets.tree_paths import SCENE_OBJECTS_TREE
from dextrah.assets.trees import TreeUse
from dextrah.envs.registration import SUPPLIED_BY_RUN, TaskEntry, register_program_tasks
from dextrah.envs.rizon_sharpa.common import RS_ROBOT_TREES

from .program_env_cfg import (
    DextrahRizonSharpaCspaceReposingForcePenaltyProgramEnvCfg,
    DextrahRizonSharpaCspaceReposingGravityAnnealProgramEnvCfg,
    DextrahRizonSharpaCspaceReposingProgramEnvCfg,
)

_TREES = {**RS_ROBOT_TREES, SCENE_OBJECTS_TREE: TreeUse(robot=False)}

TASKS = (
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-Reposing-Program",
        DextrahRizonSharpaCspaceReposingProgramEnvCfg,
        SUPPLIED_BY_RUN,
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-Reposing-Gravity-Anneal-Program",
        DextrahRizonSharpaCspaceReposingGravityAnnealProgramEnvCfg,
        SUPPLIED_BY_RUN,
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-Reposing-Force-Penalty-Program",
        DextrahRizonSharpaCspaceReposingForcePenaltyProgramEnvCfg,
        SUPPLIED_BY_RUN,
        asset_trees=_TREES,
    ),
)

register_program_tasks(TASKS)
