"""A behaviour swap keeps the live env's structural observation record: the incoming build's
record must match it role for role before the incoming program stays installed, the env takes
the incoming record only then, and a refusal leaves the live program, its task and its record
installed and detaches the incoming program (``GraphHost.swap``)."""

import re
from collections.abc import Callable
from copy import deepcopy

import pytest
from dex_tensors.engine import Program

from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.program.obs_layout import ObservationRecord
from tests.test_graph_host_provenance import LIFT_PROGRAM_IDS, _swap_host

TASK_ID = LIFT_PROGRAM_IDS[0]
SPEC = {"builder": TASK_ID, "env_state": "reset"}


def _incoming(monkeypatch: pytest.MonkeyPatch, record: ObservationRecord) -> None:
    monkeypatch.setattr(
        ProgramEnvCfg, "observation_contract", lambda self, program, profile: record
    )


def test_a_matching_swap_installs_the_incoming_record(monkeypatch: pytest.MonkeyPatch) -> None:
    host = _swap_host(monkeypatch, TASK_ID, "physx")
    incoming = deepcopy(host.env.observation_contract)
    _incoming(monkeypatch, incoming)

    assert host.swap(SPEC)["status"] == "ok"
    assert host.env.observation_contract is incoming


def _reorder_joints(record: ObservationRecord) -> ObservationRecord:
    joints = record["policy"]["tensors"][0]["parts"][0]["basis"]["joints"]
    joints[0], joints[1] = joints[1], joints[0]
    return record


def _widen(record: ObservationRecord) -> ObservationRecord:
    tensor = record["policy"]["tensors"][0]
    tensor["shape"] = [24]
    tensor["parts"][0]["width"] = 24
    return record


def _retype(record: ObservationRecord) -> ObservationRecord:
    record["policy"]["tensors"][0]["dtype"] = "float64"
    return record


def _add_role(record: ObservationRecord) -> ObservationRecord:
    record["critic"] = deepcopy(record["policy"])
    return record


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_reorder_joints, r"policy\.tensors\[0\]\(joint_pos_noisy\)\.parts\[0\].*\.basis\.joints"),
        (_widen, r"\.shape\[0\]: built 24, recorded 23"),
        (_retype, r"\.dtype: built 'float64', recorded 'float32'"),
        (_add_role, r"observation roles differ from the live stage: live \['policy'\]"),
    ],
)
def test_a_swap_changing_the_record_is_refused_keeping_the_live_program(
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[ObservationRecord], ObservationRecord],
    reason: str,
) -> None:
    host = _swap_host(monkeypatch, TASK_ID, "physx")
    # a first swap installs a real program, whose observation cadence a rollback reconfigures
    assert host.swap(SPEC)["status"] == "ok"
    live_program, live_task = host.env.program, host.env.program_task
    live_record = host.env.observation_contract
    snapshot = deepcopy(live_record)
    detached: list[Program] = []
    monkeypatch.setattr(Program, "detach", lambda self: detached.append(self))
    _incoming(monkeypatch, change(deepcopy(live_record)))

    event = host.swap(SPEC)

    assert event["status"] == "rejected", event
    assert re.search(reason, event["reason"]), event["reason"]
    assert host.env.program is live_program and host.env.program_task is live_task
    assert host.env.observation_contract is live_record and live_record == snapshot
    assert len(detached) == 1 and detached[0] is not live_program
