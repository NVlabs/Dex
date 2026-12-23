"""The clutter lifts' agent yamls agree with the tasks' cfgs: the channels, the gaze the
foveated policy acts for, the chunks it decides, and the instructions its policy holds."""

import json
import math
from importlib import resources
from pathlib import Path
from typing import Any

import dex_rl  # noqa: F401  (registers the yamls' "dexrl:" include scheme)
import gymnasium as gym
import pytest
import torch
from dex_rl.algos.foveated_ppo.algo import FOVEATED_PPO, GAZE_BC_KEYS
from dex_rl.config import EvaluationConfig, ResolvedEvaluationSchedule
from dex_rl.nn.text.instruction_table import load_instruction_vocabulary
from dex_rl.utils.dex_rl_cfg import resolve_dex_rl_entry_point
from neural_blocks import build_block_from_dict
from neural_blocks.utils.yaml_load import load_yaml, resolve_path

from dextrah.assets.object_nouns import (
    OBJECT_NOUNS_FILE,
    instruction_vocabulary,
    load_object_nouns,
)
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.envs.registration import AgentKey
from dextrah.envs.rizon_sharpa.clutter_lift import agents
from dextrah.envs.rizon_sharpa.clutter_lift.gym_setup import TASKS
from dextrah.nodes.frozen_vision_encoder import padded_patch_grid, patch_token_count
from dextrah.program.contract import image_port

TEACHER, FOVEATED, FIXED_CAMERA, TACTILE_FOVEATED, TACTILE_FIXED_CAMERA = (
    task.id for task in TASKS
)
AGENT_KEYS = {
    TEACHER: AgentKey.PPO,
    FOVEATED: AgentKey.FOVEATED_PPO,
    FIXED_CAMERA: AgentKey.PPO,
    TACTILE_FOVEATED: AgentKey.FOVEATED_PPO,
    TACTILE_FIXED_CAMERA: AgentKey.PPO,
}
ALGORITHMS = {
    TEACHER: "ppo",
    FOVEATED: FOVEATED_PPO,
    FIXED_CAMERA: "ppo",
    TACTILE_FOVEATED: FOVEATED_PPO,
    TACTILE_FIXED_CAMERA: "ppo",
}
# The tasks whose policy reads a camera's image through the fusion block, in chunks.
CAMERA_TASKS = [FOVEATED, FIXED_CAMERA]
# The image each camera task's evaluation video shows.
VIDEO_IMAGES = {FOVEATED: image_port("foveated"), FIXED_CAMERA: image_port("left")}


def _cfg(task: str) -> ProgramEnvCfg:
    return gym.spec(task).kwargs["env_cfg_entry_point"]()


def _agent_path(task: str) -> Path:
    """The agent yaml the task's gym registration names."""
    module, _, name = gym.spec(task).kwargs[AGENT_KEYS[task].value].partition(":")
    assert module == agents.__name__
    return Path(agents.__file__).parent / name


def _agent(task: str) -> dict[str, Any]:
    return load_yaml(str(_agent_path(task)))


def _vision_tokens(task: str) -> int:
    """How many tokens the task's frozen encoder gives of its camera's image."""
    cfg = _cfg(task)
    patch_size = cfg.frozen_vision_encoder.patch_size
    if task == FOVEATED:
        return patch_token_count(cfg.foveated_camera.foveated_res, patch_size)
    (camera,) = cfg.cameras.values()
    rows, cols = padded_patch_grid(camera.img_height, camera.img_width, patch_size)
    return rows * cols


@pytest.mark.parametrize("task", list(AGENT_KEYS))
def test_agent_observations_are_the_task_layouts(task: str) -> None:
    layouts = _cfg(task).obs_layouts()
    agent = _agent(task)
    policy = list(layouts.roles["policy"].names)

    assert agent["obs_groups"]["obs"] == policy
    assert agent["obs_groups"]["states"] == list(layouts.roles["critic"].names)
    assert list(agent["policy"]["obs_specs"]) == policy
    # The env renders exactly when the policy reads a camera's channel.
    seen = [part.name for part in layouts.roles["policy"].parts if part.kind == "vision"]
    assert bool(agent["policy"].get("requires_cameras", False)) == bool(seen)
    assert (task != TEACHER) == bool(seen)


@pytest.mark.parametrize("task", list(AGENT_KEYS))
def test_dex_rl_finds_the_agent_yaml_under_its_algorithm(task: str) -> None:
    """A host given the task id alone resolves the yaml by the run's algorithm."""
    agent = _agent_path(task)
    assert _agent(task)["algorithm"] == ALGORITHMS[task]

    resolved = resolve_dex_rl_entry_point(task, ALGORITHMS[task])

    assert resolved is not None
    assert Path(resolved).resolve() == agent.resolve()


def test_foveated_task_registers_no_ppo_yaml() -> None:
    """Plain PPO would train the gaze dims as part of the robot's action."""
    assert resolve_dex_rl_entry_point(FOVEATED, "ppo") is None


def test_foveated_agent_clones_the_gaze_part_of_the_env_action() -> None:
    cfg, agent = _cfg(FOVEATED), _agent(FOVEATED)
    head = agent["policy"]["graph"]["action_head"]

    assert head["type"] == "MotorGazeGaussianActionHeadBlock"
    assert head["gaze_action_dim"] == cfg.non_robot_action_dim()
    assert set(agent["algo_cfg"]["gaze_bc"]) == GAZE_BC_KEYS
    # The gaze's scale can reach the teacher's inside the head's bounds.
    low, high = head["log_std_bounds"]
    assert math.exp(low) < agent["algo_cfg"]["gaze_bc"]["scale"] < math.exp(high)
    # A deterministic rollout executes the head's mode, whose later controls hold the gaze.
    assert head["predict_outputs"]["mode"] == "mode"


def _differences(mine: object, other: object, path: str = "") -> set[str]:
    """The dotted paths at which two loaded yamls differ, a list counting as one value."""
    if isinstance(mine, dict) and isinstance(other, dict):
        return {
            found
            for key in mine.keys() | other.keys()
            for found in _differences(mine.get(key), other.get(key), f"{path}.{key}".lstrip("."))
        }
    return set() if mine == other else {path}


def test_fixed_camera_agent_is_the_foveated_agent_without_a_gaze() -> None:
    """Every other value is the foveated policy's, so a change to one config that the other
    does not follow fails here."""
    fixed, foveated = _agent(FIXED_CAMERA), _agent(FOVEATED)
    head = "policy.graph.action_head"
    fixed_head = fixed["policy"]["graph"]["action_head"]

    assert _differences(fixed, foveated) == {
        "algorithm",
        # the gaze: its channel, its part of the action, its cloning loss
        "state_obs_keys",
        "policy.obs_specs.gaze_state",
        "obs_groups.obs",
        "obs_groups.states",
        f"{head}.type",
        f"{head}.gaze_action_dim",
        "algo_cfg.gaze_bc",
        # the image: how many tokens it is, and what the video shows
        "policy.graph.vision_fusion.num_tokens",
        "policy.graph.vision_encoder.input_dim",
        "evaluation.video.observations.image_keys",
        # the task's env count: its whole rollout as one minibatch, and the part of that whose
        # gradients fit in memory with those tokens
        "algo_cfg.minibatch_size",
        "critic.minibatch_size",
        "algo_cfg.micro_batch_size",
        "critic.micro_batch_size",
    }
    assert fixed_head["type"] == "GaussianActionHeadBlock"
    without_gaze = [key for key in foveated["state_obs_keys"] if key != "gaze_state"]
    assert fixed["state_obs_keys"] == without_gaze
    assert "gaze_bc" not in fixed["algo_cfg"]
    # A deterministic rollout executes the head's mode.
    assert fixed_head["predict_outputs"]["mode"] == "mode"


@pytest.mark.parametrize("task", CAMERA_TASKS)
def test_camera_agent_decides_whole_chunks_and_the_env_renders_for_decisions(task: str) -> None:
    cfg, agent = _cfg(task), _agent(task)
    chunk = agent["policy"]["graph"]["action_head"]["action_chunk_size"]

    assert chunk > 1
    # A chunked policy looks once per decision, so the env encodes the camera's image for those
    # states and not for the ones in between.
    assert cfg.policy_observations_at_decision_steps
    sequence = agent["algo_cfg"]["seq_length"]
    assert agent["rollout_horizon"] % sequence == 0 and sequence % chunk == 0
    # Minibatches hold whole sequences, counted in decisions, and are cut into equal
    # micro-batches of whole sequences. The default env count's rollout is one minibatch.
    decisions_per_env = agent["rollout_horizon"] // chunk
    for block in (agent["algo_cfg"], agent["critic"]):
        assert block["minibatch_size"] == cfg.scene.num_envs * decisions_per_env
        assert block["micro_batch_size"] % (sequence // chunk) == 0
        assert block["minibatch_size"] % block["micro_batch_size"] == 0


@pytest.mark.parametrize("task", CAMERA_TASKS)
def test_camera_exploration_reads_the_critics_state_channels(task: str) -> None:
    layouts = _cfg(task).obs_layouts()
    exploration = _agent(task)["algo_cfg"]["exploration"]

    keys = list(exploration["obs_specs"])
    critic = {part.name: part for part in layouts.roles["critic"].parts}
    assert set(keys) <= set(critic)
    assert all(critic[key].kind == "state" for key in keys)
    # The target and the predictor embed the same channels in the same order.
    for graph in ("target_graph", "predictor_graph"):
        assert exploration[graph]["concat"]["inputs"] == keys


@pytest.mark.parametrize("task", CAMERA_TASKS)
def test_camera_fusion_takes_what_the_task_publishes(task: str) -> None:
    cfg, agent = _cfg(task), _agent(task)
    graph = agent["policy"]["graph"]

    lookup, fusion = graph["instruction_tokens"], graph["vision_fusion"]
    assert lookup["inputs"] == {"code": "instruction_code"}
    assert fusion["inputs"] == {
        "vision_tokens": "vision_tokens",
        "language_tokens": lookup["outputs"]["tokens"],
        "language_padding": lookup["outputs"]["padding"],
    }
    assert fusion["width"] == lookup["width"]
    encoder = cfg.frozen_vision_encoder
    assert fusion["vision_dim"] == encoder.embed_dim
    assert fusion["num_tokens"] == _vision_tokens(task)
    # The readout's projection is as wide as the embedding the fusion gives for two envs'
    # vision tokens and three-token instructions.
    readout = fusion["outputs"]["embedding"]
    embedding = build_block_from_dict(dict(fusion))(
        {
            "vision_tokens": torch.zeros(2, fusion["num_tokens"], fusion["vision_dim"]),
            "language_tokens": torch.zeros(2, 3, fusion["width"]),
            "language_padding": torch.zeros(2, 3, dtype=torch.bool),
        }
    )[readout]
    assert graph["vision_encoder"]["inputs"] == [readout]
    assert graph["vision_encoder"]["input_dim"] == embedding.shape[-1]

    # The state keys are every policy channel the fusion does not take, in order.
    parts = cfg.obs_layouts().roles["policy"].parts
    encoded = {"vision_tokens", "instruction_code"}
    assert agent["state_obs_keys"] == [part.name for part in parts if part.name not in encoded]
    # The normalizer leaves them as they are; the yaml names them once, at its top level.
    assert set(agent["obs_normalization_ignore_keys"]) == encoded
    normalizer = agent["algo_cfg"]["normalization"]["obs"]
    assert normalizer["ignore_keys"] == "${obs_normalization_ignore_keys}"


@pytest.mark.parametrize("task", CAMERA_TASKS)
def test_the_policys_instructions_are_the_ones_the_env_gives(task: str) -> None:
    """The policy's table rows are counted by the env's instruction indices, so the checked-in
    list must be the vocabulary of the objects' nouns, in its order. dex-rl refuses a run
    whose digests differ, after the job is scheduled; this fails before."""
    path = _agent(task)["policy"]["graph"]["instruction_tokens"]["instructions_path"]

    # dex-rl reaches the file through the package, never the working directory.
    assert path == f"pkg:{agents.__name__.replace('.', '/')}/grasp_instructions.json"
    resolved = Path(resolve_path(path))
    assert resolved == Path(agents.__file__).parent / "grasp_instructions.json"
    # The file ships with the installed package.
    assert resources.files(agents).joinpath("grasp_instructions.json").is_file()
    held = load_instruction_vocabulary(resolved)
    given = instruction_vocabulary(load_object_nouns(OBJECT_NOUNS_FILE))
    assert held == given
    assert json.loads(resolved.read_text()) == list(given)


@pytest.mark.parametrize("task", CAMERA_TASKS)
def test_camera_agent_evaluates_fifty_times_with_a_video_of_the_policys_image(task: str) -> None:
    cfg, agent = _cfg(task), _agent(task)
    evaluation = EvaluationConfig.from_dict(agent["evaluation"])
    episode_steps = round(cfg.episode_length_s / (cfg.sim_dt * cfg.decimation))
    schedule = ResolvedEvaluationSchedule.from_config(
        evaluation, episode_length_steps=episode_steps, rollout_horizon=agent["rollout_horizon"]
    )

    training_steps = agent["algo_cfg"]["num_updates"] * agent["rollout_horizon"]
    assert training_steps // schedule.frequency_steps == 50
    video = evaluation.video
    assert video.enabled and video.type == "observations"
    # The video is of three envs' images, which the task hands out beside its observations,
    # and asks for no frame the policy did not render.
    assert video.observations.image_keys == [VIDEO_IMAGES[task]]
    assert video.observations.num_envs_to_record == 3
    assert not video.observations.render_every_step
