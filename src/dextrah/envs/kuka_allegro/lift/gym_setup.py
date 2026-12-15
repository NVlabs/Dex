"""Gym registration for the Kuka-Allegro lift program task family."""

from dextrah.assets.tree_paths import (
    DISTILLATION_TEXTURES_TREE,
    SCENE_OBJECTS_TREE,
    VISDEX_OBJECTS_TREE,
)
from dextrah.assets.trees import TreeUse
from dextrah.envs.kuka_allegro.common import KA_ROBOT_TREES
from dextrah.envs.registration import AgentKey, AgentYaml, TaskEntry, register_program_tasks

from . import agents
from .program_env_cfg import (
    DextrahKukaAllegroLiftDistillDepthProgramEnvCfg,
    DextrahKukaAllegroLiftDistillProgramEnvCfg,
    DextrahKukaAllegroLiftDistillStateProgramEnvCfg,
    DextrahKukaAllegroLiftPoseProgramEnvCfg,
    DextrahKukaAllegroLiftProgramEnvCfg,
)

_PPO_CFG = AgentYaml(AgentKey.PPO, agents.__name__, "dex_rl_ppo_cfg.yaml")

# The table; the cspace task spawns primitives. A mesh-object task also reads the object library
# and the textures tree, which Newton Warp paints its clone-plan object from and the RGB student
# randomizes.
_LIFT_TREES = {**KA_ROBOT_TREES, SCENE_OBJECTS_TREE: TreeUse(robot=False)}
_MESH_LIFT_TREES = {
    **_LIFT_TREES,
    VISDEX_OBJECTS_TREE: TreeUse(robot=False),
    DISTILLATION_TEXTURES_TREE: TreeUse(robot=False),
}

TASKS = (
    TaskEntry(
        "Dextrah-KukaAllegro-Cspace-Lift-Program",
        DextrahKukaAllegroLiftProgramEnvCfg,
        _PPO_CFG,
        asset_trees=_LIFT_TREES,
    ),
    TaskEntry(
        "Dextrah-KukaAllegro-Pose-Lift-Program",
        DextrahKukaAllegroLiftPoseProgramEnvCfg,
        _PPO_CFG,
        asset_trees=_MESH_LIFT_TREES,
    ),
    TaskEntry(
        "Dextrah-KukaAllegro-Pose-Lift-Distill-Program",
        DextrahKukaAllegroLiftDistillProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_dagger_cfg.yaml"),
        asset_trees=_MESH_LIFT_TREES,
    ),
    TaskEntry(
        "Dextrah-KukaAllegro-Pose-Lift-Distill-State-Program",
        DextrahKukaAllegroLiftDistillStateProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_dagger_state_cfg.yaml"),
        asset_trees=_MESH_LIFT_TREES,
    ),
    TaskEntry(
        "Dextrah-KukaAllegro-Pose-Lift-Distill-Depth-Program",
        DextrahKukaAllegroLiftDistillDepthProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_dagger_depth_cfg.yaml"),
        asset_trees=_MESH_LIFT_TREES,
    ),
)

register_program_tasks(TASKS)
