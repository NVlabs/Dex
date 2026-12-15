"""Rizon-Sharpa lift teacher and its stereo, left + wrist and fisheye + wrist DAgger students.

Recipes live in ``configs/train/lift/rizon_sharpa_lift_*.yaml``.
"""

from dextrah.assets.tree_paths import (
    DISTILLATION_TEXTURES_TREE,
    SCENE_OBJECTS_TREE,
    VISDEX_OBJECTS_TREE,
)
from dextrah.assets.trees import TreeUse
from dextrah.envs.registration import (
    AgentKey,
    AgentYaml,
    TaskEntry,
    register_program_tasks,
)
from dextrah.envs.rizon_sharpa.common import RS_ROBOT_TREES
from dextrah.envs.rizon_sharpa.lift import agents

from .program_env_cfg import (
    DextrahRizonSharpaLiftDistillFisheyeWristProgramEnvCfg,
    DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg,
    DextrahRizonSharpaLiftDistillProgramEnvCfg,
    DextrahRizonSharpaLiftProgramEnvCfg,
)

# The table, the object library and the textures tree, which Newton Warp paints the clone-plan
# object from and the students randomize.
_TREES = {
    **RS_ROBOT_TREES,
    SCENE_OBJECTS_TREE: TreeUse(robot=False),
    VISDEX_OBJECTS_TREE: TreeUse(robot=False),
    DISTILLATION_TEXTURES_TREE: TreeUse(robot=False),
}

TASKS = (
    TaskEntry(
        "Dextrah-RizonSharpa-Lift-Program",
        DextrahRizonSharpaLiftProgramEnvCfg,
        AgentYaml(AgentKey.PPO, agents.__name__, "dex_rl_ppo_cfg.yaml"),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Lift-Distill-Program",
        DextrahRizonSharpaLiftDistillProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_dagger_cfg.yaml"),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program",
        DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_dagger_left_wrist_cfg.yaml"),
        asset_trees=_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-Lift-Distill-FisheyeWrist-Program",
        DextrahRizonSharpaLiftDistillFisheyeWristProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_dagger_fisheye_wrist_cfg.yaml"),
        asset_trees=_TREES,
    ),
)

register_program_tasks(TASKS)
