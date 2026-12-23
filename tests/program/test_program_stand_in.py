"""A deployment plan over a stand-in scope (``engine.stand_in``).

The foveated camera's shape in miniature. Training renders a small traced image. The
deployed policy instead samples it out of a larger lens frame that the sim plant renders and
streams. The plan derived from the training build must give the policy the sampler and not
the lens or the traced node. The sim complement must hold the lens and never the traced node
or its readers, and the lens port's contract must come from its camera record, since
training never computes the lens.
"""

from dataclasses import dataclass
from typing import Any

import pytest
import torch
from dex_tensors import engine
from dex_tensors.engine import (
    IdempotentStatefulNode,
    InertNode,
    Node,
    NodeCfg,
    OutTensor,
    TensorRef,
    Tick,
    build,
    pin,
)

from dextrah.deployment.program.host import decision_reads
from dextrah.program.contract import raw_image_port
from dextrah.program.deploy import (
    ComplementProcess,
    Process,
    cut_reads,
    deploy_build_for,
    export_deployment_plan,
    training_only,
    validate_deployment,
)
from dextrah.sensors.camera import CameraRecord

NUM_ENVS = 2
LENS_PORT = raw_image_port("lens")
RECORD = CameraRecord(
    stream="lens",
    cell_camera="head",
    mounted=False,
    link=None,
    pos=[0.0, 0.0, 1.0],
    quat_xyzw=[0.0, 0.0, 0.0, 1.0],
    height=4,
    width=4,
    intrinsic_matrix=None,
    intrinsics_source_resolution=None,
    focal_length_mm=2.0,
    horizontal_aperture_mm=4.0,
)
CONSTRUCTED: list[str] = []
ENCODED: list[str] = []


def tensor(value: object) -> torch.Tensor:
    """A wired input, which the engine resolves to its tensor when a node reads it."""
    assert isinstance(value, torch.Tensor)
    return value


def clock(tick: Tick) -> TensorRef:
    """The clock's output as the ref a ``refresh_on=`` subscription takes during the build."""
    ref = tick.tick
    assert isinstance(ref, TensorRef)
    return ref


class World:
    """The simulator the privileged nodes read: a frame counter."""

    def __init__(self) -> None:
        self.frame = 0


class TracedNode(IdempotentStatefulNode):
    """Training's direct trace of the small image."""

    requires_env = True
    refresh_after_reset = True

    def __init__(self, cfg: NodeCfg, env: World) -> None:
        CONSTRUCTED.append(type(self).__name__)
        self.env = env
        self.image = OutTensor()
        self.transform = OutTensor()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.transform = torch.ones(NUM_ENVS, 3)

    def refresh(self) -> None:
        self.image = torch.full((NUM_ENVS, 2, 2, 3), self.env.frame, dtype=torch.uint8)


@dataclass(kw_only=True)
class TracedCfg(NodeCfg):
    class_type = TracedNode


class LensNode(IdempotentStatefulNode):
    """The deployed camera: the whole lens frame."""

    requires_env = True
    refresh_after_reset = True

    def __init__(self, cfg: NodeCfg, env: World) -> None:
        CONSTRUCTED.append(type(self).__name__)
        self.env = env
        self.frame = OutTensor()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pass

    def refresh(self) -> None:
        self.frame = torch.full((NUM_ENVS, 4, 4, 3), self.env.frame, dtype=torch.uint8)


@dataclass(kw_only=True)
class LensCfg(NodeCfg):
    class_type = LensNode


class GazeNode(Node):
    def __init__(self, cfg: NodeCfg, *, action: engine.Ref) -> None:
        CONSTRUCTED.append(type(self).__name__)
        self.action = action
        self.gaze = OutTensor()

    def compute(self) -> None:
        self.gaze = tensor(self.action)[:, :1]


@dataclass(kw_only=True)
class GazeCfg(NodeCfg):
    class_type = GazeNode


class SamplerNode(Node):
    """The small image out of the lens frame."""

    def __init__(self, cfg: NodeCfg, *, frame: engine.Ref, gaze: engine.Ref) -> None:
        CONSTRUCTED.append(type(self).__name__)
        self.frame = frame
        self.gaze = gaze
        self.image = OutTensor()

    def compute(self) -> None:
        self.image = tensor(self.frame)[:, ::2, ::2]


@dataclass(kw_only=True)
class SamplerCfg(NodeCfg):
    class_type = SamplerNode


class EncoderNode(Node):
    """The policy's reader of the image."""

    def __init__(self, cfg: NodeCfg, *, image: engine.Ref) -> None:
        CONSTRUCTED.append(type(self).__name__)
        self.image = image
        self.tokens = OutTensor()

    def compute(self) -> None:
        ENCODED.append(type(self).__name__)
        self.tokens = tensor(self.image).float() * 2.0


@dataclass(kw_only=True)
class EncoderCfg(NodeCfg):
    class_type = EncoderNode


class TeacherNode(Node):
    """A privileged reader of the traced node's other output (a training label)."""

    requires_env = True

    def __init__(self, cfg: NodeCfg, env: World, *, transform: engine.Ref) -> None:
        CONSTRUCTED.append(type(self).__name__)
        self.transform = transform
        self.label = OutTensor()

    def compute(self) -> None:
        self.label = tensor(self.transform).sum(-1)


@dataclass(kw_only=True)
class TeacherCfg(NodeCfg):
    class_type = TeacherNode


def build_task(
    world: World | None,
    deploy: engine.DeployBuild | None = None,
    *,
    policy_outputs: tuple[str, ...] = ("tokens",),
    policy_input: str = "lens",
    camera_records: dict[str, CameraRecord] | None = None,
    sim_outputs: tuple[str, ...] = (),
    policy_port: str = LENS_PORT,
) -> tuple[engine.Graph, engine.Program, list[Process | ComplementProcess], dict[str, Any]]:
    if camera_records is None:
        camera_records = {LENS_PORT: RECORD}
    with build("stand_in_plan", deploy=deploy) as g:
        sim_tick = Tick(name="sim_tick")
        action = engine.external("action", shape=(NUM_ENVS, 2))
        gaze = GazeCfg().make(action=action)
        traced = TracedCfg().make(world, refresh_on=clock(sim_tick))
        with engine.stand_in(serves=traced.image, shape=(2, 2, 3), dtype=torch.uint8) as scope:
            lens = LensCfg().make(world, refresh_on=clock(sim_tick))
            sampled = SamplerCfg().make(frame=lens.frame, gaze=gaze.gaze)
            scope.substitute(sampled.image)
        encoder = EncoderCfg().make(image=sampled.image)
        teacher = TeacherCfg().make(world, transform=traced.transform)
        outputs = {"tokens": encoder.tokens, "label": teacher.label}
        inputs = {"lens": lens.frame, "traced": traced.image, "sampled": sampled.image}
        processes: list[Process | ComplementProcess] = [
            Process(
                "policy",
                inputs={"action": action, policy_port: inputs[policy_input]},
                outputs={name: outputs[name] for name in policy_outputs},
                camera_records=camera_records,
            ),
            ComplementProcess("sim", extra_outputs={name: outputs[name] for name in sim_outputs}),
        ]

    def step(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        action.set(value)
        sim_tick.step()
        return encoder.tokens, teacher.label

    program = g.program(step=step, deployment=processes)
    handles = {"sim_tick": sim_tick, "action": action, "encoder": encoder, "lens": lens}
    return g, program, processes, handles


@pytest.fixture(autouse=True)
def _clear_log() -> None:
    CONSTRUCTED.clear()
    ENCODED.clear()


def exported() -> tuple[engine.Graph, dict[str, Any]]:
    world = World()
    g, program, processes, _ = build_task(world)
    program.setup(warmup_args={"step": (torch.zeros(NUM_ENVS, 2),)})
    regions = validate_deployment(g, processes)
    return g, export_deployment_plan(g, program, processes, regions)


def test_training_runs_the_traced_node_and_never_the_deployed_chain() -> None:
    world = World()
    g, program, _, h = build_task(world)
    assert sorted(CONSTRUCTED) == ["EncoderNode", "GazeNode", "TeacherNode", "TracedNode"]
    program.setup(warmup_args={"step": (torch.zeros(NUM_ENVS, 2),)})
    world.frame = 3
    getattr(program, "step")(torch.zeros(NUM_ENVS, 2))
    assert torch.equal(h["encoder"].tokens, torch.full((NUM_ENVS, 2, 2, 3), 6.0))
    assert training_only(g) == {"traced", "teacher"}


def test_the_policy_holds_the_sampler_and_the_complement_the_lens() -> None:
    _, plan = exported()
    policy, sim = plan["processes"]["policy"], plan["processes"]["sim"]
    assert policy["members"] == ["encoder", "gaze", "sampled"]
    # the complement renders the lens and never the traced node or its reader
    assert sim["members"] == ["lens", "sim_tick"]
    assert sim["outputs"] == {"lens.frame": "lens.frame"}


def test_the_lens_port_contract_is_its_camera_record() -> None:
    _, plan = exported()
    policy, sim = plan["processes"]["policy"], plan["processes"]["sim"]
    assert policy["input_shapes"][LENS_PORT] == [RECORD["height"], RECORD["width"], 3]
    assert policy["input_dtypes"][LENS_PORT] == "torch.uint8"
    assert sim["output_shapes"]["lens.frame"] == [RECORD["height"], RECORD["width"], 3]
    assert sim["output_dtypes"]["lens.frame"] == "torch.uint8"
    assert plan["camera_records"] == {LENS_PORT: RECORD}


def test_the_policy_deploy_build_samples_the_streamed_lens_frame() -> None:
    _, plan = exported()
    CONSTRUCTED.clear()
    g, _, _, h = build_task(None, deploy_build_for(plan, "policy"))
    assert sorted(CONSTRUCTED) == ["EncoderNode", "GazeNode", "SamplerNode"]
    policy = plan["processes"]["policy"]
    assert cut_reads(g, policy["members"]) == {policy["inputs"][LENS_PORT]}
    assert policy["input_shapes"][LENS_PORT] == [4, 4, 3]
    h["action"].set(torch.zeros(NUM_ENVS, 2))
    frame = torch.arange(NUM_ENVS * 48, dtype=torch.uint8).reshape(NUM_ENVS, 4, 4, 3)
    pin(g.ref("lens.frame"), frame)
    assert torch.equal(h["encoder"].tokens, frame[:, ::2, ::2].float() * 2.0)


def test_the_sim_deploy_build_renders_the_lens_and_not_the_traced_node() -> None:
    _, plan = exported()
    CONSTRUCTED.clear()
    world = World()
    g, _, _, h = build_task(world, deploy_build_for(plan, "sim"))
    assert CONSTRUCTED == ["LensNode"]
    g.reset()
    world.frame = 7
    h["sim_tick"].step()
    assert torch.equal(h["lens"].frame, torch.full((NUM_ENVS, 4, 4, 3), 7, dtype=torch.uint8))
    assert not isinstance(h["lens"], InertNode)


def test_a_process_reaching_a_training_only_node_is_refused() -> None:
    g, _, processes, _ = build_task(World(), policy_outputs=("tokens", "label"))
    with pytest.raises(
        RuntimeError, match="closure reaches 'teacher', which runs only in training"
    ):
        validate_deployment(g, processes)


def test_a_process_reading_the_served_output_is_refused() -> None:
    g, _, processes, _ = build_task(World(), policy_input="traced")
    with pytest.raises(RuntimeError, match="reads 'traced.image', which runs only in training"):
        validate_deployment(g, processes)


def test_a_stand_in_port_without_a_camera_record_is_refused_at_export() -> None:
    g, program, processes, _ = build_task(World(), camera_records={})
    program.setup(warmup_args={"step": (torch.zeros(NUM_ENVS, 2),)})
    regions = validate_deployment(g, processes)
    with pytest.raises(RuntimeError, match="stand-in member's output"):
        export_deployment_plan(g, program, processes, regions)


def test_a_sim_output_produced_only_in_training_is_refused() -> None:
    g, _, processes, _ = build_task(World(), sim_outputs=("label",))
    with pytest.raises(
        RuntimeError, match=r"\[sim\] output 'label' reads 'teacher.label', which runs only in"
    ):
        validate_deployment(g, processes)


def test_a_cut_at_the_substitute_takes_the_trained_shape() -> None:
    g, program, processes, _ = build_task(
        World(), policy_input="sampled", policy_port="image", camera_records={}
    )
    # the gaze that reads the action now runs in the sim, upstream of the cut
    del processes[0].inputs["action"]
    program.setup(warmup_args={"step": (torch.zeros(NUM_ENVS, 2),)})
    regions = validate_deployment(g, processes)
    plan = export_deployment_plan(g, program, processes, regions)
    policy = plan["processes"]["policy"]
    assert policy["members"] == ["encoder"]
    assert policy["input_shapes"]["image"] == [2, 2, 3]
    assert policy["input_dtypes"]["image"] == "torch.uint8"


def test_after_its_action_a_decision_leaves_what_reads_the_substitute_as_the_network_read_it() -> (
    None
):
    _, plan = exported()
    g, _, _, h = build_task(None, deploy_build_for(plan, "policy"))
    reads = decision_reads(g, {"encoder.tokens", "gaze.gaze"}, {"encoder.tokens"})
    assert reads == {"gaze.gaze"}
    h["action"].set(torch.zeros(NUM_ENVS, 2))
    pin(g.ref("lens.frame"), torch.ones(NUM_ENVS, 4, 4, 3, dtype=torch.uint8))
    ENCODED.clear()  # the training export's runs
    observed = h["encoder"].tokens.clone()  # the decision's observation
    h["action"].set(torch.ones(NUM_ENVS, 2))  # the action moves the look
    for key in sorted(reads):
        node, _, attr = key.rpartition(".")
        getattr(g.nodes[node], attr)
    assert ENCODED == ["EncoderNode"]
    assert torch.equal(g.buffer("encoder.tokens"), observed)
    # the moved look did reach the encoder: a read of its output would have run it again
    h["encoder"].tokens
    assert ENCODED == ["EncoderNode", "EncoderNode"]
