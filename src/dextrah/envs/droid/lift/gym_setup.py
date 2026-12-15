"""Gym registration for the Droid FR3 lift program task family.

`Dextrah-Droid-Lift` is the Droid lift teacher and `Dextrah-Droid-Lift-Distill` its stereo
DAgger student, both on the channels of `obs_layouts.py`.
Their recipes are ``configs/train/lift/droid_lift_*.yaml``.
"""

from dextrah.assets.tree_paths import (
    CUBE_ASSETS_TREE,
    DISTILLATION_TEXTURES_TREE,
    FABRICS_OBJECTS_TREE,
    SCENE_OBJECTS_TREE,
)
from dextrah.assets.trees import TreeUse
from dextrah.envs.registration import AgentKey, AgentYaml, TaskEntry, register_program_tasks
from dextrah.robots.droid.profile import DROID_FR3_PROFILE_CFG

from . import agents
from .program_env_cfg import (
    DextrahDroidLiftDistillProgramEnvCfg,
    DextrahDroidLiftProgramEnvCfg,
)

# fabrics-sim's robot tree, which the simulator spawns from and the fabric and the profile read
# on the deployed robot too, and its world primitives; the table, the cubes and the textures,
# which the RGB student randomizes and Newton Warp paints a clone-plan cube from.
_LIFT_TREES = {
    DROID_FR3_PROFILE_CFG.asset_tree: TreeUse(robot=True),
    FABRICS_OBJECTS_TREE: TreeUse(robot=True),
    SCENE_OBJECTS_TREE: TreeUse(robot=False),
    CUBE_ASSETS_TREE: TreeUse(robot=False),
    DISTILLATION_TEXTURES_TREE: TreeUse(robot=False),
}

TASKS = (
    TaskEntry(
        "Dextrah-Droid-Lift",
        DextrahDroidLiftProgramEnvCfg,
        AgentYaml(AgentKey.PPO, agents.__name__, "dex_rl_ppo_cfg.yaml"),
        asset_trees=_LIFT_TREES,
    ),
    TaskEntry(
        "Dextrah-Droid-Lift-Distill",
        DextrahDroidLiftDistillProgramEnvCfg,
        AgentYaml(AgentKey.DAGGER, agents.__name__, "dex_rl_dagger_cfg.yaml"),
        asset_trees=_LIFT_TREES,
    ),
)

register_program_tasks(TASKS)
