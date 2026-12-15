"""Kit-free program registration for rizon_sharpa/insertion/plug_socket."""

from dextrah.assets.tree_paths import PLUG_SOCKET_TREE, SCENE_OBJECTS_TREE
from dextrah.assets.trees import TreeUse
from dextrah.envs.registration import (
    AgentKey,
    AgentYaml,
    TaskEntry,
    register_program_tasks,
)
from dextrah.envs.rizon_sharpa.common import RS_ROBOT_TREES
from dextrah.envs.rizon_sharpa.insertion import agents

from .program_env_cfg import (
    DextrahRizonSharpaPlugSocketBCProgramEnvCfg,
    DextrahRizonSharpaPlugSocketProgramEnvCfg,
)

# The plug and socket and the table. The object spawns one USD sub-prim, which Newton Warp
# refuses, so no textures.
_TREES = {
    **RS_ROBOT_TREES,
    PLUG_SOCKET_TREE: TreeUse(robot=False),
    SCENE_OBJECTS_TREE: TreeUse(robot=False),
}

TASKS = (
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-PlugSocket-Program",
        DextrahRizonSharpaPlugSocketProgramEnvCfg,
        AgentYaml(AgentKey.PPO, agents.__name__, "dex_rl_cspace_fmb_ppo_cfg.yaml"),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-PlugSocket-BC-Program",
        DextrahRizonSharpaPlugSocketBCProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_cspace_fmb_dagger_bc_cfg.yaml"),
        asset_trees=_TREES,
    ),
)

register_program_tasks(TASKS)
