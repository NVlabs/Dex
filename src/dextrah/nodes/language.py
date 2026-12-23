"""The episode's language instruction, as its place in the run's vocabulary.

A run can give only a finite, known set of instructions, so an env tells a policy which one
an episode has by its index in that set. The policy's own table of the instructions' text
features must count the same set: both sides state its digest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.assets.object_nouns import grasp_instruction, instruction_vocabulary
from dextrah.program.bases import ComputeNode, IdempotentPrivilegedNode
from dextrah.program.deploy import choices_digest

if TYPE_CHECKING:
    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.scene.clutter_objects import ClutterObjectSourceNode

# An observation carries an instruction's place in the vocabulary as this many binary
# digits, each 0.0 or 1.0: a policy is handed its observations as floats clipped to a few
# units, which a place written as one number would not survive. dex-rl's
# ``InstructionTokensBlock`` reads the same code (``dex_rl.nn.text.instruction_table``).
INSTRUCTION_CODE_BITS = 16


def encode_instruction_index(index: torch.Tensor) -> torch.Tensor:
    """Places in the vocabulary as binary digits, least significant first.

    Args:
        index: Places below ``2 ** INSTRUCTION_CODE_BITS``, int64, shape (...).

    Returns:
        (..., INSTRUCTION_CODE_BITS) float32 of 0.0 and 1.0.
    """
    digits = torch.arange(INSTRUCTION_CODE_BITS, device=index.device)
    return ((index[..., None] >> digits) & 1).float()


class LanguageInstructionNode(IdempotentPrivilegedNode):
    """Each env's instruction for its current target: to pick up the object of its noun.

    A reset writes the instruction of the envs it resets, after the object source has drawn
    their targets; it is held until the env's next reset.

    Outputs: ``instruction_index`` (num_envs,) int64, the instruction's place in
    ``vocabulary``; and ``instruction_vocabulary_digest`` (num_envs, 1) int64, the same in
    every env, by which a reader of the place checks that it counts the same vocabulary.

    Raises:
        ValueError: The vocabulary does not fit the code.
    """

    def __init__(
        self,
        cfg: LanguageInstructionNodeCfg,
        env: DexProgramEnv,
        *,
        target_object_index: Ref,
        object_source: ClutterObjectSourceNode,
    ) -> None:
        self.target_object_index = target_object_index
        nouns = object_source.nouns
        self.vocabulary = instruction_vocabulary(nouns)
        if len(self.vocabulary) > 2**INSTRUCTION_CODE_BITS:
            raise ValueError(
                f"the vocabulary's {len(self.vocabulary)} instructions do not fit the "
                f"{INSTRUCTION_CODE_BITS} binary digits an observation carries"
            )
        place = {text: index for index, text in enumerate(self.vocabulary)}
        # Per env and object slot, the place of the instruction to pick up the slot's object.
        self._places = [
            [place[grasp_instruction(nouns[name])] for name in row]
            for row in object_source.object_names
        ]
        self.instruction_index = OutTensor()
        self.instruction_vocabulary_digest = OutTensor()
        self._allocated = False

    def _allocate(self) -> None:
        num_envs, device = self.info.num_envs, self.info.device
        self.instruction_index = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.instruction_vocabulary_digest = torch.full(
            (num_envs, 1), choices_digest(self.vocabulary), dtype=torch.long, device=device
        )
        self._slot_places = torch.tensor(self._places, dtype=torch.long, device=device)
        self._allocated = True

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if not self._allocated:
            self._allocate()
        if env_ids is None:
            env_ids = torch.arange(self.info.num_envs, device=self.info.device)
        self.instruction_index[env_ids] = self._slot_places[
            env_ids, self.target_object_index[env_ids]
        ]


@dataclass(kw_only=True)
class LanguageInstructionNodeCfg(NodeCfg):
    class_type = LanguageInstructionNode


class InstructionCodeNode(ComputeNode):
    """An instruction's place in the vocabulary in binary, which is how a policy observes it.

    The node runs wherever the policy does: in training the place comes from the env's
    instruction, and on a robot from whoever chooses the instruction.

    Outputs: ``instruction_code`` (num_envs, INSTRUCTION_CODE_BITS) float32 of 0.0 and 1.0,
    least significant digit first.
    """

    def __init__(self, cfg: InstructionCodeNodeCfg, *, instruction_index: Ref) -> None:
        self.instruction_index = instruction_index
        self.instruction_code = OutTensor()

    def compute(self) -> None:
        self.instruction_code = encode_instruction_index(self.instruction_index)


@dataclass(kw_only=True)
class InstructionCodeNodeCfg(NodeCfg):
    class_type = InstructionCodeNode
