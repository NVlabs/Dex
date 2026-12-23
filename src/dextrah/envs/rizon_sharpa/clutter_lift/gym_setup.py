"""Kit-free program registration for rizon_sharpa/clutter_lift."""

from dextrah.assets.tree_paths import (
    DISTILLATION_TEXTURES_TREE,
    SCENE_OBJECTS_TREE,
    VISDEX_OBJECTS_TREE,
)
from dextrah.assets.trees import TreeUse
from dextrah.envs.registration import AgentKey, AgentYaml, TaskEntry, register_program_tasks
from dextrah.envs.rizon_sharpa.common import RS_ROBOT_TREES, RS_TACTILE_TREES

from . import agents
from .program_env_cfg import (
    DextrahRizonSharpaClutterLiftProgramEnvCfg,
    DextrahRizonSharpaFixedCameraClutterLiftProgramEnvCfg,
    DextrahRizonSharpaFoveatedClutterLiftProgramEnvCfg,
    DextrahRizonSharpaTactileFixedCameraClutterLiftProgramEnvCfg,
    DextrahRizonSharpaTactileFoveatedClutterLiftProgramEnvCfg,
)

# The table and the clutter's objects; a camera policy's scene also draws the table's and
# the robot's textures, and a policy with touch also reads its tactile maps.
_TEACHER_TREES = {
    **RS_ROBOT_TREES,
    SCENE_OBJECTS_TREE: TreeUse(robot=False),
    VISDEX_OBJECTS_TREE: TreeUse(robot=False),
}
_CAMERA_TREES = {**_TEACHER_TREES, DISTILLATION_TEXTURES_TREE: TreeUse(robot=False)}
_TACTILE_CAMERA_TREES = {**_CAMERA_TREES, **RS_TACTILE_TREES}

TASKS = (
    TaskEntry(
        "Dextrah-RizonSharpa-ClutterLift-Program",
        DextrahRizonSharpaClutterLiftProgramEnvCfg,
        AgentYaml(AgentKey.PPO, agents.__name__, "dex_rl_ppo_cfg.yaml"),
        asset_trees=_TEACHER_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-FoveatedClutterLift-Program",
        DextrahRizonSharpaFoveatedClutterLiftProgramEnvCfg,
        AgentYaml(AgentKey.FOVEATED_PPO, agents.__name__, "dex_rl_foveated_ppo_cfg.yaml"),
        asset_trees=_CAMERA_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-FixedCameraClutterLift-Program",
        DextrahRizonSharpaFixedCameraClutterLiftProgramEnvCfg,
        AgentYaml(AgentKey.PPO, agents.__name__, "dex_rl_fixed_camera_ppo_cfg.yaml"),
        asset_trees=_CAMERA_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program",
        DextrahRizonSharpaTactileFoveatedClutterLiftProgramEnvCfg,
        AgentYaml(AgentKey.FOVEATED_PPO, agents.__name__, "dex_rl_tactile_foveated_ppo_cfg.yaml"),
        asset_trees=_TACTILE_CAMERA_TREES,
    ),
    TaskEntry(
        "Dextrah-RizonSharpa-TactileFixedCameraClutterLift-Program",
        DextrahRizonSharpaTactileFixedCameraClutterLiftProgramEnvCfg,
        AgentYaml(AgentKey.PPO, agents.__name__, "dex_rl_tactile_fixed_camera_ppo_cfg.yaml"),
        asset_trees=_TACTILE_CAMERA_TREES,
    ),
)

register_program_tasks(TASKS)
