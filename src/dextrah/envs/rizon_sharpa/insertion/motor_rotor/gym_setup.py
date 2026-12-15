"""Kit-free program registration for rizon_sharpa/insertion/motor_rotor."""

from dextrah.assets.tree_paths import MOTOR_ROTOR_TREE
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
    DextrahRizonSharpaMotorRotorInsertionBCProgramEnvCfg,
    DextrahRizonSharpaMotorRotorInsertionProgramEnvCfg,
)

# The insertion trees and the rotor and stator's dataset tree.
_TREES = {**RS_INSERTION_TREES, MOTOR_ROTOR_TREE: TreeUse(robot=False)}

TASKS = (
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-MotorRotorInsertion-Program",
        DextrahRizonSharpaMotorRotorInsertionProgramEnvCfg,
        AgentYaml(AgentKey.PPO, agents.__name__, "dex_rl_cspace_fmb_ppo_cfg.yaml"),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Cspace-MotorRotorInsertion-BC-Program",
        DextrahRizonSharpaMotorRotorInsertionBCProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_cspace_fmb_dagger_bc_cfg.yaml"),
        asset_trees=_TREES,
    ),
)

register_program_tasks(TASKS)
