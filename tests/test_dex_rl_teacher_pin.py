"""Check which dex-rl runs the launcher pins their ADR curriculum for, without Isaac Sim.

A stage chain's passthrough reaches every stage, so the ``--teacher_ckpt`` its BC stage
needs reaches its PPO stage too. Only a run whose algorithm consumes the teacher is pinned,
whether or not it states its own ADR start: a PPO stage that states no ADR start keeps its
curriculum instead of freezing at the teacher's level, and never resolves the teacher.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dex_rl.utils.distributed import DistributedContext

from dextrah.compat.isaaclab_cfg import resolve_presets
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, sidecar_path
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs, observation_catalog
from dextrah.training.asset_inputs import TEACHER as TEACHER_ROLE
from tests.test_stage_source import StageProgramCfg

TRAIN = Path(__file__).resolve().parents[1] / "scripts/rl/train.py"
TEACHER = "wandb:<entity>/proj/teacher"


def _pin_block() -> ast.Module:
    """Execute native input consumption and finalization, with the imports they read."""
    tree = ast.parse(TRAIN.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    start = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "consumed"
    )
    end = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "finalized_env_cfg"
    )
    imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module
        in {
            "dextrah.training.teacher_adr",
            "dex_rl.algos.registry",
            "dextrah.training.asset_inputs",
            "dextrah.training.asset_pins",
            "dextrah.training.stage_source",
        }
    ]
    return ast.Module(body=[*imports, *main.body[start : end + 1]], type_ignores=[])


@pytest.mark.parametrize(
    ("algorithm", "env_hydra_args", "pinned"),
    [
        ("dagger", [], True),  # a distillation student runs at its teacher's level
        ("dagger", ["env.starting_adr_increments=20"], True),  # a BC stage, frozen at its start
        ("ppo", [], False),  # a chain's PPO stage, handed the BC stage's teacher
        ("ppo", ["env.starting_adr_increments=50"], False),
    ],
)
def test_only_a_run_consuming_its_teacher_pins_to_the_teachers_adr_level(
    tmp_path: Path, algorithm: str, env_hydra_args: list[str], pinned: bool
) -> None:
    teacher_file = tmp_path / "latest_teacher.pth"
    torch.save({"update": 7}, teacher_file)
    record = RoleObs(policy=ObsLayout("minimal", (ObsPart("x", 1),))).contract(
        {"policy": {"x": torch.zeros(2, 1)}}, action_dim=1, basis={}
    )
    CheckpointMetadata(adr_level=7.0, obs_contract=observation_catalog(record)).save(
        sidecar_path(str(teacher_file))
    )
    resolved = []

    def resolve_checkpoint(ref: str, dist_ctx: DistributedContext) -> str:
        resolved.append(ref)
        return str(teacher_file)

    exp = SimpleNamespace(
        algorithm=algorithm,
        teacher_ckpt=TEACHER,
        init_policy_ckpt=None,
        init_components=None,
        embedding=None,
    )
    cfg = StageProgramCfg()
    resolve_presets(cfg)
    if env_hydra_args:
        cfg.starting_adr_increments = int(env_hydra_args[0].split("=")[1])
    starting_level = cfg.starting_adr_increments
    namespace = {
        "exp": exp,
        "_env_hydra_args": env_hydra_args,
        "dist_ctx": DistributedContext(device="cpu"),
        "resolve_checkpoint": resolve_checkpoint,
        "run_assets": SimpleNamespace(pins={}, resume=None),
        "input_snapshot_dir": tmp_path / "inputs",
        "env_cfg": cfg,
        "args_cli": SimpleNamespace(resume=None),
        "pbt_enabled": False,
        "evaluation_uses_viewport": False,
    }
    exec(compile(_pin_block(), str(TRAIN), "exec"), namespace)
    consumes = algorithm == "dagger"
    # The run's private copy of the file resolved once.
    loaded = str(tmp_path / "inputs" / TEACHER_ROLE / "nn" / teacher_file.name)
    assert resolved == ([TEACHER] if consumes else [])
    record = namespace["finalized_env_cfg"]
    assert record["starting_adr_increments"] == (
        7 if pinned and not env_hydra_args else starting_level
    )
    assert record["enable_adr_advancement"] is (not pinned)
    # The algorithm loads the copy; the recorded config keeps the ref.
    assert namespace["consumed"].algorithm_config(exp).teacher_ckpt == (
        loaded if consumes else TEACHER
    )
    assert exp.teacher_ckpt == TEACHER
    assert list(namespace["asset_state"].lineage) == ([TEACHER_ROLE] if consumes else [])
