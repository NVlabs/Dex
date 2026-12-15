"""The asset bindings the simulator probes share: a probe recipe's stage, or the suite's pins."""

from pathlib import Path

from neural_blocks.utils.yaml_load import load_yaml

from dextrah.assets.trees import bind_trees, task_trees
from dextrah.training.asset_pins import bind_run_trees
from dextrah.training.launch import load_recipe, program_agent_yaml
from tests.conftest import ASSET_TREES, suite_tree_pins

PROBE_ASSET_RECIPES = dict.fromkeys(
    (
        "Dextrah-RizonSharpa-Cspace-PlugSocket-Program",
        "Dextrah-RizonSharpa-Cspace-PlugSocket-BC-Program",
    ),
    Path(__file__).resolve().parents[2]
    / "configs/train/insertion/rizon_sharpa_insertion_posttrain_plug_socket.yaml",
)


def bind_probe_assets(task_id: str) -> None:
    """Replace this process's bindings with the trees a probe of ``task_id`` reads.

    A task with a probe recipe binds its recipe stage's roots, validated against the task's and
    the stage agent's declarations. Any other task binds the trees it declares at the suite's
    pins (``tests/asset_trees.yaml``, and fabrics-sim's table for the trees it pins); a tree-free
    one clears any previous bindings.
    """
    if task_id not in PROBE_ASSET_RECIPES:
        bind_trees(
            {tree: suite_tree_pins()[tree] for tree in task_trees(task_id)},
            pinned_by=str(ASSET_TREES),
        )
        return
    recipe = load_recipe(str(PROBE_ASSET_RECIPES[task_id]))
    stages = [stage for stage in recipe.stages if stage.cli_args["task"] == task_id]
    if len(stages) != 1:
        raise ValueError(f"{recipe.path}: expected exactly one stage for {task_id}")
    stage = stages[0]
    agent_cfg = load_yaml(program_agent_yaml(recipe, stage))
    bind_run_trees(
        task_id,
        agent_cfg,
        stage.assets,
        resume_checkpoint=None,
        pinned_by=f"simulator probe: {task_id}",
    )
