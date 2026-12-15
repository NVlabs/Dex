"""Kit-free program registration for kuka_allegro/cspace_reposing."""

from dextrah.assets.tree_paths import SCENE_OBJECTS_TREE
from dextrah.assets.trees import TreeUse
from dextrah.envs.kuka_allegro.common import KA_ROBOT_TREES
from dextrah.envs.registration import SUPPLIED_BY_RUN, TaskEntry, register_program_tasks

from .program_env_cfg import (
    DextrahKukaAllegroCspaceReposingContactGatedGravityAnnealProgramEnvCfg,
    DextrahKukaAllegroCspaceReposingContactGatedProgramEnvCfg,
    DextrahKukaAllegroCspaceReposingGravityAnnealProgramEnvCfg,
    DextrahKukaAllegroCspaceReposingProgramEnvCfg,
)

_TREES = {**KA_ROBOT_TREES, SCENE_OBJECTS_TREE: TreeUse(robot=False)}

TASKS = (
    TaskEntry(
        "Dextrah-KukaAllegro-Cspace-Reposing-Program",
        DextrahKukaAllegroCspaceReposingProgramEnvCfg,
        SUPPLIED_BY_RUN,
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-KukaAllegro-Cspace-Reposing-Gravity-Anneal-Program",
        DextrahKukaAllegroCspaceReposingGravityAnnealProgramEnvCfg,
        SUPPLIED_BY_RUN,
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-KukaAllegro-Cspace-Reposing-Contact-Gated-Program",
        DextrahKukaAllegroCspaceReposingContactGatedProgramEnvCfg,
        SUPPLIED_BY_RUN,
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-KukaAllegro-Cspace-Reposing-Contact-Gated-Gravity-Anneal-Program",
        DextrahKukaAllegroCspaceReposingContactGatedGravityAnnealProgramEnvCfg,
        SUPPLIED_BY_RUN,
        asset_trees=_TREES,
    ),
)

register_program_tasks(TASKS)
