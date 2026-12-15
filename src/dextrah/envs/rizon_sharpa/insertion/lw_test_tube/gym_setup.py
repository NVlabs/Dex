"""Kit-free program registration for rizon_sharpa/insertion/lw_test_tube."""

from dextrah.assets.tree_paths import LW_TEST_TUBE_TREE
from dextrah.assets.trees import TreeUse
from dextrah.envs.registration import (
    AgentKey,
    AgentYaml,
    TaskEntry,
    register_program_tasks,
)
from dextrah.envs.rizon_sharpa.common import RS_INSERTION_TREES
from dextrah.envs.rizon_sharpa.insertion import agents

from .program_env_cfg import (
    DextrahRizonSharpaLWTestTubeBCProgramEnvCfg,
    DextrahRizonSharpaLWTestTubeProgramEnvCfg,
)

# The insertion trees and the test tube and rack's dataset tree.
_TREES = {**RS_INSERTION_TREES, LW_TEST_TUBE_TREE: TreeUse(robot=False)}

TASKS = (
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-LWTestTube-Program",
        DextrahRizonSharpaLWTestTubeProgramEnvCfg,
        AgentYaml(AgentKey.PPO, agents.__name__, "dex_rl_cspace_fmb_ppo_cfg.yaml"),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-LWTestTube-BC-Program",
        DextrahRizonSharpaLWTestTubeBCProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_cspace_fmb_dagger_bc_cfg.yaml"),
        asset_trees=_TREES,
    ),
)

register_program_tasks(TASKS)
