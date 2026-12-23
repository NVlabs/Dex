"""A categorical operator input preserves its training wire and authenticates its choices."""

import copy
from dataclasses import dataclass
from typing import Any

import pytest
import torch
from dex_tensors.engine import NodeCfg, OutTensor, ProgressiveStatefulNode, Ref, build, external

from dextrah.deployment.checkpoint_metadata import plan_declaration_digest
from dextrah.deployment.program.schema import (
    PlanSchemaError,
    validate_plan,
    verify_commanded_inputs,
    verify_plan_digest,
)
from dextrah.program.deploy import (
    Commanded,
    ComplementProcess,
    Process,
    choices_digest,
    export_deployment_plan,
    validate_deployment,
)

CHOICES = ("red", "green", "blue")


class Selected(ProgressiveStatefulNode):
    def __init__(self, cfg: NodeCfg, *, choice: Ref) -> None:
        self.choice = choice
        self.value = OutTensor()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.value = torch.zeros(2, dtype=torch.int64)

    def step(self) -> None:
        self.value = self.choice


@dataclass(kw_only=True)
class SelectedCfg(NodeCfg):
    class_type = Selected


def export(choices: tuple[str, ...] | None = CHOICES) -> dict[str, Any]:
    with build("commanded") as graph:
        choice = external("choice", shape=(2,), dtype=torch.int64)
        selected = SelectedCfg().make(choice=choice)
        port = (
            choice if choices is None else Commanded(choice, choices=choices, stated_as="palette")
        )
        processes = [Process("policy", inputs={"choice": port}, outputs={"value": selected.value})]

    def advance(value: torch.Tensor) -> None:
        choice.set(value)
        selected.step()

    program = graph.program(advance=advance, deployment=processes)
    program.setup(warmup_args={"advance": (torch.tensor([1, 2]),)})
    getattr(program, "advance")(torch.tensor([1, 2]))
    assert selected.value.tolist() == [1, 2]
    regions = validate_deployment(graph, processes)
    plan = export_deployment_plan(graph, program, processes, regions)
    verify_plan_digest(plan, plan_declaration_digest(graph, processes))
    verify_commanded_inputs(plan, processes)
    return plan


def test_commanded_export_preserves_the_wire_and_scalar_int64_spec() -> None:
    plan = export()
    policy = plan["processes"]["policy"]
    assert policy["inputs"] == {"choice": "choice"}
    assert policy["input_shapes"] == {"choice": []}
    assert policy["input_dtypes"] == {"choice": "torch.int64"}
    assert policy["commanded"] == {
        "choice": {
            "choices": list(CHOICES),
            "digest": choices_digest(CHOICES),
            "stated_as": "palette",
        }
    }


def test_plain_plan_has_no_commanded_field_and_keeps_its_digest() -> None:
    import hashlib

    plan = export(None)
    assert "commanded" not in plan["processes"]["policy"]
    assert plan["plan_digest"] == "v2:" + hashlib.sha256(b"policy:choice").hexdigest()[:16]


def test_old_plan_is_refused_against_a_commanded_declaration() -> None:
    with pytest.raises(PlanSchemaError, match="digest"):
        verify_plan_digest(export(None), export()["plan_digest"])


@pytest.mark.parametrize("change", ["missing", "reordered", "statement"])
def test_serialized_declaration_cannot_change_under_the_same_digest(change: str) -> None:
    plan = export()
    with build("declared"):
        choice = external("choice", shape=(2,), dtype=torch.int64)
        declarations = [
            Process(
                "policy",
                inputs={"choice": Commanded(choice, choices=CHOICES, stated_as="palette")},
                outputs={},
            )
        ]
    policy = plan["processes"]["policy"]
    if change == "missing":
        del policy["commanded"]
    elif change == "reordered":
        record = policy["commanded"]["choice"]
        record["choices"].reverse()
        record["digest"] = choices_digest(tuple(record["choices"]))
    elif change == "statement":
        policy["commanded"]["choice"]["stated_as"] = "another_palette"
    else:
        raise AssertionError(change)
    with pytest.raises(PlanSchemaError, match="commanded inputs"):
        verify_commanded_inputs(plan, declarations)


@pytest.mark.parametrize("choices", [(), ("red", "red"), ("",), (" ",)])
def test_commanded_rejects_invalid_choices_at_construction(choices: tuple[str, ...]) -> None:
    with build("invalid"):
        ref = external("choice", shape=(1,), dtype=torch.int64)
        with pytest.raises(ValueError, match="choices"):
            Commanded(ref, choices=choices, stated_as="palette")


@pytest.mark.parametrize("field,value", [("choices", []), ("digest", True), ("stated_as", "")])
def test_schema_refuses_malformed_commanded_record(field: str, value: object) -> None:
    plan = copy.deepcopy(export())
    plan["processes"]["policy"]["commanded"]["choice"][field] = value
    with pytest.raises(PlanSchemaError, match="commanded"):
        validate_plan(plan, source="test")


@pytest.mark.parametrize(
    "source",
    ["sim", "external", "extra_output_named_alike", "robot_output_named_alike", "sim_key_shadowed"],
)
def test_a_commanded_port_is_one_the_sim_produces(source: str) -> None:
    with build(f"commanded_{source}") as graph:
        draw = external("draw", shape=(2,), dtype=torch.int64)
        drawn = SelectedCfg().make(choice=draw)
        other = SelectedCfg().make(choice=draw)
        choice = draw if source in ("external", "extra_output_named_alike") else drawn.value
        selected = SelectedCfg().make(choice=choice)
        extra_outputs = {
            "sim": {},
            "external": {},
            "extra_output_named_alike": {"draw": drawn.value},
            "robot_output_named_alike": {"drawn.value": drawn.value},
            "sim_key_shadowed": {"drawn.value": other.value},
        }[source]
        robot: list[Process] = []
        if source == "robot_output_named_alike":
            robot = [Process("robot", inputs={"draw": draw}, outputs={"drawn": drawn.value})]
        processes = [
            *robot,
            Process(
                "policy",
                inputs={"choice": Commanded(choice, choices=CHOICES, stated_as="palette")},
                outputs={"value": selected.value},
            ),
            ComplementProcess("sim", extra_outputs=extra_outputs),
        ]
    if source == "sim":
        validate_deployment(graph, processes)
        return
    read = "draw" if source in ("external", "extra_output_named_alike") else "drawn.value"
    with pytest.raises(
        RuntimeError, match=f"commanded port 'choice' reads '{read}', which the sim"
    ):
        validate_deployment(graph, processes)
