"""Per-checkpoint runtime state needed for deployment.

The deployment plan describes the *graph* the policy was trained
against — node configs, process assignments, transport topology. The
plan is built once at the start of training and never changes.

Some pieces of graph *state* however do change during training and need
to travel with each individual checkpoint. ``adr_level`` is the canonical
example: the curriculum advances as training progresses, so the right
ADR level for a given checkpoint is whatever the stepper had advanced
to at the moment that checkpoint was written.

``CheckpointMetadata`` is a small pickle sidecar saved next to every
``.pth`` checkpoint (``foo.pth`` → ``foo_meta.pkl``). ``scripts/rl/train.py``
installs the writer that dex_rl's checkpoint save calls, and dex_rl uploads
it beside the ``.pth``; deploy/play discovers it by stripping the checkpoint
suffix.

Keep this struct narrow. If something can be derived from the task cfg
or the plan, it does not belong here.
"""

from __future__ import annotations

import math
import os
import pickle
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dex_tensors.engine import Graph, Program

    from dextrah.program.deploy import ComplementProcess, Process
    from dextrah.program.obs_layout import ObservationCatalog

_SIDECAR_SUFFIX = "_meta.pkl"


@dataclass
class CheckpointMetadata:
    """Runtime graph state captured when a checkpoint is written.

    All fields are optional so an absent field never breaks loading; a
    consumer that needs a particular field refuses a sidecar without it
    (``sidecar_adr_increments``).
    """

    # ADR curriculum position when this checkpoint was saved. Snapshotted
    # from ``ADRHandle.num_increments()`` in the training process. Consumed at deploy
    # by ADRValueProviderNode to reproduce the hyperparameter values the
    # policy was trained against.
    adr_level: float | None = None

    # PROGRAM path: the resolved values of the deployment plan's FROZEN
    # ports at save time — {ref key: numpy array}. These are the
    # per-checkpoint world constants (ADR-derived fabric params,
    # obs-annealing coefficient, nominal pose/FK, table calibration)
    # that the sim process streams during sim-in-the-loop testing and
    # that NOTHING streams on the real robot: the program host pins
    # them from here (scaffold.resolve_frozen_statics). Bitwise the values
    # training used — no reimplemented interpolation to drift.
    frozen_ports: dict | None = None

    # Full per-env training samples of every frozen port (including the
    # nominal-declared ones the launcher never pins from here) — provenance
    # and validation only, e.g. checking a cell's measured table pose lies
    # inside the training perturbation range before arming.
    frozen_ports_sample: dict | None = None
    # {ref key: reason} for declared frozen ports that could not be
    # resolved at save time — lets deploy attribute the TRUE cause
    # instead of misreading absence as a stale sidecar.
    frozen_ports_errors: dict | None = None

    # Integrity stamp: refuse to deploy a checkpoint against a
    # mismatched plan rather than fail weirdly.
    task: str | None = None
    plan_digest: str | None = None

    obs_contract: ObservationCatalog | None = None

    @classmethod
    def from_program(cls, program: Program, task: str | None = None) -> CheckpointMetadata:
        """Program-path snapshot: ADR position + the plan's frozen ports.

        ``program`` is the built Program (carries the graph and, when the
        task declares one, the deployment plan). Frozen ports are the
        inputs each Process wraps in ``Frozen`` — resolved from the live
        training graph so the sidecar holds exactly the values the policy
        trained against at this checkpoint.
        """
        # local: loading a sidecar (deploy) needs only the stdlib; the
        # contract's package pulls in dex_tensors
        from dextrah.program.contract import ADRHandle, PlanHandle

        meta = cls(task=task)
        g = program.graph

        # Graph.buffer(): RAW last-computed buffers, NOT resolving reads —
        # resolution outside the engine's stage machinery can recompute
        # stateful chains against stale state (observed: ADR params
        # recomputed at level 0 mid-save). The snapshot must be what
        # training actually used — the buffer as the last tick left it.
        adr_num_increments = ADRHandle(program).num_increments()
        if adr_num_increments is not None:
            meta.adr_level = float(adr_num_increments.float().mean())
        plan = PlanHandle.find(program)
        if plan is not None:
            frozen = {}
            samples = {}
            errors = {}
            for proc in plan.processes:
                nominals = proc.frozen_nominals
                for port in sorted(proc.frozen):
                    key = port
                    try:
                        key = plan.frozen_ref_key(proc, port)
                        value = g.buffer(key).detach().cpu()
                        samples[key] = value.numpy().copy()
                        if port not in nominals:
                            # canonicalize to single-env shape: deploy pins
                            # one env; batched constants are identical (or,
                            # for env-varying draws, the plan declares a
                            # nominal and this branch is skipped)
                            if value.ndim >= 1 and value.shape[0] > 1:
                                value = value[:1]
                            frozen[key] = value.numpy().copy()
                    except Exception as e:  # never kill a checkpoint save
                        errors[key] = f"{type(e).__name__}: {e}"
                        print(
                            f"[checkpoint-meta] WARNING: frozen port "
                            f"{key!r} unresolvable ({type(e).__name__}: "
                            f"{e}); omitted from the sidecar"
                        )
            meta.frozen_ports = frozen or None
            meta.frozen_ports_sample = samples or None
            meta.frozen_ports_errors = errors or None
            meta.plan_digest = plan_declaration_digest(g, plan.processes)
        return meta

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> CheckpointMetadata:
        with open(path, "rb") as f:
            return pickle.load(f)


def plan_declaration_digest(g: Graph, plan_decl: Sequence[Process | ComplementProcess]) -> str:
    """The plan integrity stamp: a digest over the declared frozen-port ref
    keys, input port names and commanded choices' identities and statement keys.

    Written into each checkpoint sidecar by ``from_program`` and RE-COMPUTED
    at deploy from the running task's declaration — a mismatch means the
    checkpoint was trained against a different plan than the code about to
    serve it, and the deploy must refuse rather than fail weirdly.
    """
    import hashlib
    import json

    from dextrah.program.contract import PlanHandle

    plan = PlanHandle(g, plan_decl)
    digest = hashlib.sha256()
    # robot processes only: the SIM complement's ports are DERIVED (filled
    # by validate_deployment, which training runs and deploy does not) —
    # including them made the digest context-dependent and irreproducible
    # at deploy. Robot declarations are deterministic in every build and
    # are what deploy serves.
    for proc in plan.robot_processes():
        for port in sorted(proc.frozen):
            digest.update(plan.frozen_ref_key(proc, port).encode())
        for port in sorted(proc.inputs):
            digest.update(f"{proc.name}:{port}".encode())
        for port, record in sorted(proc.commanded.items()):
            identity = json.dumps((proc.name, port, record["digest"], record["stated_as"]))
            digest.update(f"commanded:{identity}".encode())
    # scheme-prefixed: v1 digests (no prefix) included the sim complement
    # and cannot be recomputed at deploy — consumers refuse those
    return "v2:" + digest.hexdigest()[:16]


def sidecar_path(checkpoint_path: str) -> str:
    """Return the metadata sidecar path for a given checkpoint path.

    ``/path/to/foo.pth`` → ``/path/to/foo_meta.pkl``. The ``.pth`` suffix
    is optional; any extension (or none) is stripped before appending
    ``_meta.pkl``, so this works for any checkpoint naming.
    """
    base, _ = os.path.splitext(checkpoint_path)
    return base + _SIDECAR_SUFFIX


def adr_increment_count(level: float, sidecar: str, purpose: str) -> int:
    """The ADR increment count a sidecar's recorded ``adr_level`` stands for.

    ``from_program`` stores the mean of the per-env counts as a float, so a
    level within 1e-6 of an integer is that integer. ``purpose`` says why the
    caller needs the level; the refusal ends with it.

    Raises:
        ValueError: a non-finite or non-integral level.
    """
    if not math.isfinite(level) or abs(level - round(level)) > 1e-6:
        raise ValueError(f"{sidecar} adr_level={level} is not an ADR increment count: {purpose}")
    return round(level)


def sidecar_adr_increments(sidecar: str, purpose: str) -> int:
    """The ADR increment count the sidecar at ``sidecar`` records.

    ``purpose`` says why the caller needs the level; every refusal ends with it.

    Raises:
        FileNotFoundError: no sidecar at ``sidecar``.
        ValueError: it carries no ``adr_level``, or a non-finite or non-integral one.
    """
    if not os.path.isfile(sidecar):
        raise FileNotFoundError(f"no CheckpointMetadata sidecar at {sidecar}: {purpose}")
    level = CheckpointMetadata.load(sidecar).adr_level
    if level is None:
        raise ValueError(f"{sidecar} carries no adr_level: {purpose}")
    return adr_increment_count(level, sidecar, purpose)


def load_alongside(checkpoint_path: str) -> CheckpointMetadata | None:
    """Load the sidecar next to ``checkpoint_path`` if one exists.

    Returns ``None`` if the sidecar is missing — callers decide how to
    handle that (warn, fall back, error).
    """
    path = sidecar_path(checkpoint_path)
    if not os.path.exists(path):
        return None
    return CheckpointMetadata.load(path)
