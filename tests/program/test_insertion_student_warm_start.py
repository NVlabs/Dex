"""The RS FMB students warm-started from a student checkpoint (``init_policy_ckpt``).

The warm-start contract is executed, not asserted. Both students are built on CPU on the
observation space their programs derive (the host's own ``_derive_observation_space`` over
the dry cycle), through dex-rl's ``assemble_algorithm`` from the agent yaml of each
``configs/train/insertion/rizon_sharpa_insertion_distill_posttrain_fmb_<modality>.yaml``,
the checkpoint passed the way a run's ``-- --init_policy_ckpt=<ref>`` passes it. A checkpoint
written from the student in the trainer's schema loads into a fresh student through the
registry's warm-start hook (``warm_start_from_checkpoint``), and the same call refuses an FMB
layout one column short.

Two test-only substitutions, neither touching a policy tensor:
``embedding.augmentation.background.dir`` points at a tmp dir holding one empty ``.jpg`` (it
stands for the distillation-assets mount; dex-rl validates the block whenever ``teacher_ckpt``
is set), and ``teacher_ckpt`` names a file that does not exist, so a read would fail the test
(both agent yamls set ``perform_surgery: false``, and ``build_teacher=False`` is dex_scale's
learner path; the student policy is the same ``build_policy`` either way).
"""

from functools import lru_cache
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import dex_rl  # noqa: F401 — registers the dexrl: include scheme
import dex_rl.utils.env as dex_rl_env
import pytest
import torch
from dex_rl.algos.registry import assemble_algorithm
from dex_rl.config import TrainingRunConfig
from dex_rl.core.policy import OBS_NORMALIZER_MODULE, VALUE_NORMALIZER_MODULE
from dex_rl.utils.checkpoint import build_checkpoint_state
from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.env import EnvInfo
from gymnasium import spaces

from dextrah.envs.dex_program_env import DexProgramEnv
from dextrah.robots.base import create_action_layout
from dextrah.training.launch import REPO_ROOT, load_recipe, render_hydra_args
from tests.program.conftest import fake_env_for
from tests.program.cpu_boundary import apply_cpu_boundary
from tests.recipe_paths import recipe_path

MODALITIES = ("vision", "visuotactile")
# Policy tensors the warm start loads (the checkpoint's policy keys less the three
# value-normalizer keys), the action head's two free log-std bound buffers included.
LOADED_KEYS = {"vision": 191, "visuotactile": 210}
# Those two buffers describe how ``log_std`` is stored (its space marker and bounds): a
# checkpoint whose descriptors differ from the student's has its ``log_std`` converted on load.
LOG_STD_DESCRIPTORS = ("._free_log_std_space", "._free_log_std_bounds")
NUM_ENVS = 2


def _recipe(modality: str) -> Path:
    return recipe_path(f"rizon_sharpa_insertion_distill_posttrain_fmb_{modality}.yaml")


@lru_cache(maxsize=None)
def _observation(case_name: str) -> tuple[spaces.Dict, int, int]:
    """A program student's role Dict as the host derives it, its action width and its
    episode horizon: the program built on the fake env, cut at the simulator, one dry cycle."""
    case = import_module(f"tests.program.cases.{case_name}").CASE
    env = fake_env_for(case.cfg_factory(), NUM_ENVS)
    program = env.cfg.build_program(env)
    with pytest.MonkeyPatch.context() as monkeypatch:
        apply_cpu_boundary(program, monkeypatch)
        for key, value in case.cut_values(NUM_ENVS).items():
            program.graph.pin(program.graph.ref(key), value)
        action_dim = create_action_layout(env.profile).total_dim
        program.setup(
            warmup_args={"pre_physics_step": (torch.zeros(NUM_ENVS, action_dim),)},
            warmup_repeats={"apply_action": env.cfg.decimation},
        )
    space = DexProgramEnv._derive_observation_space(SimpleNamespace(program=program))
    return space, action_dim, env.max_episode_length


def _student(
    recipe_path: Path,
    observation: tuple[dict, int, int],
    tmp_path: Path,
    init_policy_ckpt: str | None = None,
):
    """The recipe's DAgger student as the trainer assembles it, on ``observation`` (flat
    channel shapes, action width, horizon), warm-started from ``init_policy_ckpt`` if given."""
    stage = load_recipe(str(recipe_path)).single_stage
    cfg = load_dex_rl_cfg(
        config_path=str(REPO_ROOT / stage.cli_args["config_path"]),
        algorithm=stage.cli_args["algorithm"],
        extra_args=render_hydra_args(stage.hydra_args),
    )
    background = tmp_path / "background"
    background.mkdir(exist_ok=True)
    (background / "empty.jpg").write_bytes(b"")
    cfg["embedding"]["augmentation"]["background"]["dir"] = str(background)
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id=stage.cli_args["task"],
        algorithm=stage.cli_args["algorithm"],
        num_envs=NUM_ENVS,
        device="cpu",
        teacher_ckpt=str(tmp_path / "absent_teacher.pth"),
        init_policy_ckpt=init_policy_ckpt,
    )
    shapes, action_dim, episode = observation
    exp.set_env_info(
        EnvInfo.from_dict(
            {
                "obs_groups": exp.obs_groups,
                "obs_space_shapes": shapes,
                "action_shape": (action_dim,),
                "episode_length_steps": episode,
            }
        )
    )
    exp.resolve_env_info()
    return assemble_algorithm(
        stage.cli_args["algorithm"],
        exp=exp,
        dist_ctx=DistributedContext(device="cpu"),
        buffer=None,
        build_teacher=False,
    )


def _flat(case_name: str) -> tuple[dict, int, int]:
    space, action_dim, episode = _observation(case_name)
    return dex_rl_env.flatten_role_space(space).shapes, action_dim, episode


def _student_checkpoint(modality: str, tmp_path: Path) -> Path:
    """The FMB student's checkpoint in the trainer's schema, every tensor moved off its
    initial value (fresh normalizers and masks start at the same constants in both students,
    so only a moved value proves a load); a bool mask moves by negation, keeping its dtype.
    The ``log_std`` descriptors stay as written: moved, they would describe another storage
    of ``log_std`` and the load would convert it instead of loading it."""
    student = _student(_recipe(modality), _flat(f"rizon_sharpa_fmb_distill_{modality}"), tmp_path)
    state = build_checkpoint_state(student, 1)
    state["policy"] = {
        key: tensor
        if key.endswith(LOG_STD_DESCRIPTORS)
        else ~tensor
        if tensor.dtype == torch.bool
        else tensor + 1
        for key, tensor in state["policy"].items()
    }
    path = tmp_path / f"student_{modality}.pth"
    torch.save(state, path)
    return path


@pytest.mark.parametrize("modality", MODALITIES)
def test_a_student_checkpoint_warm_starts_the_fmb_student(modality: str, tmp_path: Path) -> None:
    checkpoint = _student_checkpoint(modality, tmp_path)
    fmb_flat = _flat(f"rizon_sharpa_fmb_distill_{modality}")
    fresh = _student(_recipe(modality), fmb_flat, tmp_path).policy.state_dict()
    warm = _student(_recipe(modality), fmb_flat, tmp_path, str(checkpoint)).policy.state_dict()
    written = torch.load(checkpoint, weights_only=True)["policy"]

    # Initialisation only: the warm-started student is the from-scratch student's layout.
    assert {key: tensor.shape for key, tensor in warm.items()} == {
        key: tensor.shape for key, tensor in fresh.items()
    }
    assert set(written) == set(warm)
    value_norm = {key for key in warm if key.startswith(f"{VALUE_NORMALIZER_MODULE}.")}
    loaded = set(warm) - value_norm
    assert len(value_norm) == 3 and len(loaded) == LOADED_KEYS[modality]
    assert any(key.startswith(f"{OBS_NORMALIZER_MODULE}.") for key in loaded)
    assert [key for key in sorted(loaded) if not torch.equal(warm[key], written[key])] == []
    assert [key for key in sorted(value_norm) if not torch.equal(warm[key], fresh[key])] == []


@pytest.mark.parametrize("modality", MODALITIES)
def test_warm_start_refuses_a_layout_one_column_short(modality: str, tmp_path: Path) -> None:
    """``fabric_q`` one column short (one program channel: every role carrying it
    shrinks): the student still assembles, and the warm start from the student checkpoint is
    refused inside ``warm_start_from_checkpoint`` on the shapes it feeds."""
    checkpoint = _student_checkpoint(modality, tmp_path)
    shapes, action_dim, episode = _flat(f"rizon_sharpa_fmb_distill_{modality}")
    (width,) = shapes["fabric_q"]
    short = ({**shapes, "fabric_q": (width - 1,)}, action_dim, episode)
    _student(_recipe(modality), short, tmp_path)
    with pytest.raises(RuntimeError, match="size mismatch") as refused:
        _student(_recipe(modality), short, tmp_path, str(checkpoint))
    assert "warm_start_from_checkpoint" in [entry.name for entry in refused.traceback]
