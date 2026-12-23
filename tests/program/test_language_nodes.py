"""Tests for the instruction nodes: each env's instruction names its current target, as its
place in the run's vocabulary, and the policy observes that place in binary.

dex-rl's ``InstructionTokensBlock`` reads the code and its algorithm checks the vocabulary's
digest, so the two repos' statements of both are held equal here.
"""

from types import SimpleNamespace

import pytest
import torch
from dex_rl.nn.text import instruction_table
from dex_tensors.engine import Graph, TensorRef, build, external

from dextrah.nodes.language import (
    INSTRUCTION_CODE_BITS,
    InstructionCodeNodeCfg,
    LanguageInstructionNode,
    LanguageInstructionNodeCfg,
    encode_instruction_index,
)
from dextrah.program.bases import Info
from dextrah.program.contract import AUX
from dextrah.program.deploy import choices_digest


def _source() -> SimpleNamespace:
    """Two envs of three objects each; two of the objects are called a cup."""
    return SimpleNamespace(
        nouns={"mug": "cup", "horse": "horse", "bowl": "bowl", "goblet": "cup"},
        object_names=(("mug", "horse", "bowl"), ("bowl", "goblet", "horse")),
    )


def _node(source: SimpleNamespace) -> tuple[Graph, TensorRef, LanguageInstructionNode]:
    with build("instruction", info=Info(2, "cpu")) as graph:
        target = external("target", shape=(2,), dtype=torch.long)
        node = LanguageInstructionNodeCfg().make(
            SimpleNamespace(), target_object_index=target, object_source=source
        )
    return graph, target, node


def _texts(node: LanguageInstructionNode) -> list[str]:
    return [node.vocabulary[index] for index in node.instruction_index.tolist()]


def test_instruction_names_the_target_and_changes_only_for_reset_envs() -> None:
    graph, target, node = _node(_source())
    target.set(torch.tensor([1, 0]))
    graph.reset()

    # Env 0's slot 1 is the horse; env 1's slot 0 is the bowl.
    assert _texts(node) == ["Pick up the horse.", "Pick up the bowl."]

    target.set(torch.tensor([2, 2]))
    graph.reset(torch.tensor([1]))

    # Env 0 keeps its instruction though its target input moved; env 1's slot 2 is the horse.
    assert _texts(node) == ["Pick up the horse.", "Pick up the horse."]


def test_instruction_index_is_the_text_place_in_the_sorted_vocabulary() -> None:
    graph, target, node = _node(_source())

    assert node.vocabulary == ("Pick up the bowl.", "Pick up the cup.", "Pick up the horse.")

    target.set(torch.tensor([1, 0]))
    graph.reset()
    assert node.instruction_index.tolist() == [2, 0]
    assert node.instruction_index.dtype == torch.long

    target.set(torch.tensor([0, 1]))
    graph.reset(torch.tensor([1]))
    # Only env 1 took a new instruction: its slot 1 is the goblet, which is called a cup.
    assert node.instruction_index.tolist() == [2, 1]


def test_every_env_carries_the_digest_of_the_vocabulary_its_index_counts() -> None:
    graph, target, node = _node(_source())
    target.set(torch.tensor([1, 0]))
    graph.reset()

    digest = choices_digest(node.vocabulary)
    assert node.instruction_vocabulary_digest.tolist() == [[digest], [digest]]
    assert node.instruction_vocabulary_digest.dtype == torch.long
    # The same instructions in another order, or others, are another vocabulary.
    assert choices_digest(node.vocabulary[::-1]) != digest
    assert choices_digest(node.vocabulary[:2]) != digest


def test_a_vocabulary_too_long_for_the_code_is_refused() -> None:
    names = [f"object_{index}" for index in range(2**INSTRUCTION_CODE_BITS + 1)]
    source = SimpleNamespace(nouns={name: name for name in names}, object_names=((names[0],),))

    with pytest.raises(ValueError, match="do not fit the 16 binary digits"):
        _node(source)


def test_instruction_code_node_writes_the_place_in_binary_and_follows_it() -> None:
    with build("code", info=Info(2, "cpu")) as graph:
        index = external("instruction_index", shape=(2,), dtype=torch.long)
        node = InstructionCodeNodeCfg().make(instruction_index=index)
    index.set(torch.tensor([2, 1]))
    graph.reset()

    # Least significant digit first.
    assert node.instruction_code.shape == (2, INSTRUCTION_CODE_BITS)
    assert node.instruction_code.dtype == torch.float32
    assert node.instruction_code[:, :2].tolist() == [[0.0, 1.0], [1.0, 0.0]]
    assert not node.instruction_code[:, 2:].any()

    # Whoever names the instruction changes the code.
    index.set(torch.tensor([2, 68]))
    assert instruction_table.decode_instruction_code(node.instruction_code).tolist() == [2, 68]
    # The node needs no env, so it runs wherever the policy does.
    assert not type(node).requires_env


def test_instruction_code_survives_the_clipping_a_policy_observation_gets() -> None:
    index = torch.tensor([0, 1, 68, 255, 2**INSTRUCTION_CODE_BITS - 1])

    code = encode_instruction_index(index)

    assert code.min() == 0.0 and code.max() == 1.0
    decoded = instruction_table.decode_instruction_code(code.clamp(-5.0, 5.0))
    assert decoded.tolist() == index.tolist()


def test_the_env_and_dex_rl_state_one_instruction_contract() -> None:
    """The env's code, digest and aux key are what dex-rl's block and algorithm read."""
    vocabulary = ("Pick up the bowl.", "Pick up the cup.", "Pick up the horse.")
    index = torch.tensor([[0, 3], [200, 2**INSTRUCTION_CODE_BITS - 1]])

    assert INSTRUCTION_CODE_BITS == instruction_table.INSTRUCTION_CODE_BITS
    assert torch.equal(
        encode_instruction_index(index), instruction_table.encode_instruction_index(index)
    )
    assert choices_digest(vocabulary) == instruction_table.vocabulary_digest(vocabulary)
    assert AUX.INSTRUCTION_VOCABULARY_DIGEST == instruction_table.VOCABULARY_DIGEST_KEY
