"""Named role layouts guard both channel dictionaries and declared concatenations."""

import json
from copy import deepcopy
from dataclasses import dataclass, replace

import pytest
import torch
from dex_tensors.engine import NodeCfg, OutTensor, TensorRef, build, external

from dextrah.program.bases import ComputeNode
from dextrah.program.obs_layout import (
    ACTION_DIM,
    ObsLayout,
    ObsPart,
    ObsSource,
    RoleObs,
)
from dextrah.tasks.nodes.actions import LastActionsNodeCfg
from dextrah.tasks.observations.packing import ObsPackerNodeCfg


@pytest.fixture
def refs() -> tuple[TensorRef, TensorRef]:
    with build("obs_layout_guard"):
        actions = external("actions", shape=(2, 3))
        first = LastActionsNodeCfg().make(action=actions, name="first")
        second = LastActionsNodeCfg().make(action=actions, name="second")
        pair = first.last_actions, second.last_actions
    return pair


PARTS = (ObsPart("first", 3), ObsPart("second", 3))
LAYOUT = ObsLayout("actor", PARTS)


def packed_ref(parts: tuple[ObsPart, ...] | None = PARTS) -> TensorRef:
    with build("declared_obs_pack"):
        first = external("first", shape=(2, 3))
        second = external("second", shape=(2, 3))
        pack = ObsPackerNodeCfg(parts=parts).make(first=first, second=second)
        ref = pack.out
    return ref


def test_declared_concatenation_matches_named_layout() -> None:
    RoleObs(policy=LAYOUT).check({"policy": packed_ref()})


@pytest.mark.parametrize(
    "parts",
    [
        PARTS[::-1],
        PARTS[:1],
        (*PARTS, ObsPart("extra", 1)),
        (replace(PARTS[0], width=4), PARTS[1]),
        (ObsPart("first", None, kind="vision"), PARTS[1]),
    ],
)
def test_concatenated_role_rejects_layout_drift(parts: tuple[ObsPart, ...]) -> None:
    with pytest.raises(ValueError, match="role 'policy'.*layout 'changed'"):
        RoleObs(policy=ObsLayout("changed", parts)).check({"policy": packed_ref()})


@pytest.mark.parametrize(
    ("producer_part", "layout_part", "detail"),
    [
        (
            PARTS[0],
            replace(PARTS[0], width=4),
            "first.width: producer=3, layout=4",
        ),
        (
            ObsPart("first", None, kind="vision"),
            ObsPart("first", None, kind="tactile"),
            "first.kind: producer='vision', layout='tactile'",
        ),
    ],
)
def test_concatenated_role_reports_metadata_drift(
    producer_part: ObsPart, layout_part: ObsPart, detail: str
) -> None:
    layout = ObsLayout("changed", (layout_part, PARTS[1]))
    with pytest.raises(ValueError) as error:
        RoleObs(policy=layout).check({"policy": packed_ref((producer_part, PARTS[1]))})
    assert "role 'policy'" in str(error.value)
    assert "layout 'changed'" in str(error.value)
    message = str(error.value)
    assert message.partition("; differing fields: ")[2] == detail


def test_role_tables_accept_equal_independent_layouts() -> None:
    RoleObs(policy=replace(LAYOUT)).check_compatible(RoleObs(policy=LAYOUT))


def test_role_tables_accept_display_name_changes() -> None:
    RoleObs(policy=replace(LAYOUT, name="renamed")).check_compatible(RoleObs(policy=LAYOUT))


def test_contract_ignores_labels_batch_and_device() -> None:
    from dextrah.program.obs_layout import observation_contract_digest

    left = RoleObs(policy=LAYOUT).contract(
        {"policy": {"first": torch.zeros(2, 3), "second": torch.zeros(2, 3)}},
        action_dim=3,
        basis={},
    )
    right = RoleObs(policy=replace(LAYOUT, name="renamed")).contract(
        {"policy": {"first": torch.zeros(7, 3), "second": torch.zeros(7, 3)}},
        action_dim=3,
        basis={},
    )
    assert left == right
    assert observation_contract_digest(left) == observation_contract_digest(right)


def test_contract_resolves_actions_and_coordinates() -> None:
    part = ObsPart("last_actions", ACTION_DIM, basis=("actions",))
    table = RoleObs(policy=ObsLayout("label", (part,)))
    record = table.contract(
        {"policy": {"last_actions": torch.zeros(2, 11)}},
        action_dim=11,
        basis={"actions": {"mode": "pose_pca", "frame": "root"}},
    )
    channel = record["policy"]["tensors"][0]
    assert channel["shape"] == [11]
    assert channel["parts"][0]["width"] == 11
    assert channel["parts"][0]["basis"] == {"actions": {"mode": "pose_pca", "frame": "root"}}
    with pytest.raises(ValueError, match="last_actions.*width"):
        table.contract(
            {"policy": {"last_actions": torch.zeros(2, 11)}},
            action_dim=23,
            basis={"actions": {"mode": "cspace", "frame": "root"}},
        )
    with pytest.raises(ValueError, match="last_actions.*actions"):
        table.contract(
            {"policy": {"last_actions": torch.zeros(2, 11)}},
            action_dim=11,
            basis={},
        )


def test_contract_compares_resolved_action_width_not_symbol() -> None:
    from dextrah.program.obs_layout import check_observation_contract, observation_catalog

    table = RoleObs(policy=ObsLayout("same_label", (ObsPart("last_actions", ACTION_DIM),)))
    pose = table.contract({"policy": torch.zeros(2, 11)}, action_dim=11, basis={})
    cspace = table.contract({"policy": torch.zeros(2, 23)}, action_dim=23, basis={})
    with pytest.raises(ValueError, match="policy.*shape"):
        check_observation_contract(
            cspace, observation_catalog(pose), roles={"policy": "policy"}, source="checkpoint"
        )


def test_contract_projects_coordinates_to_consumed_parts() -> None:
    table = RoleObs(
        policy=LAYOUT,
        critic=ObsLayout("critic", (ObsPart("privileged", 1, basis=("critic_coordinates",)),)),
    )
    record = table.contract(
        {"policy": torch.zeros(2, 6)}, action_dim=3, basis={}, roles=("policy",)
    )
    assert set(record) == {"policy"}
    with pytest.raises(ValueError, match="roles"):
        table.contract({"policy": torch.zeros(2, 6)}, action_dim=3, basis={})


@pytest.mark.parametrize("value", [1.0, float("nan"), None])
def test_contract_refuses_nonidentity_coordinate_values(value: float | None) -> None:
    table = RoleObs(policy=ObsLayout("label", (ObsPart("joint_pos", 3, basis=("joints",)),)))
    with pytest.raises(ValueError, match="must contain bool, int or str values"):
        table.contract({"policy": torch.zeros(2, 3)}, action_dim=3, basis={"joints": value})


def test_contract_snapshots_plain_coordinates_and_round_trips() -> None:
    from dextrah.program.obs_layout import (
        check_observation_contract,
        observation_catalog,
        observation_contract_digest,
    )

    coordinates = {"joints": ["a", "b", "c"]}
    table = RoleObs(policy=ObsLayout("label", (ObsPart("joint_pos", 3, basis=("joints",)),)))
    record = table.contract({"policy": torch.zeros(2, 3)}, action_dim=3, basis=coordinates)
    catalog = observation_catalog(record)
    digest = observation_contract_digest(record)
    coordinates["joints"].reverse()
    assert observation_contract_digest(record) == digest
    restored = json.loads(json.dumps(catalog))
    check_observation_contract(record, restored, roles={"policy": "policy"}, source="checkpoint")
    record["policy"]["tensors"][0]["dtype"] = "float64"
    assert catalog["records"][digest]["policy"]["tensors"][0]["dtype"] == "float32"


def test_contract_preserves_named_and_packed_topology() -> None:
    table = RoleObs(policy=LAYOUT)
    named = table.contract(
        {"policy": {"first": torch.zeros(2, 3), "second": torch.zeros(2, 3)}},
        action_dim=3,
        basis={},
    )
    packed = table.contract({"policy": torch.zeros(2, 6)}, action_dim=3, basis={})
    assert named["policy"]["emission"] == "named"
    assert packed["policy"]["emission"] == "packed"
    assert packed["policy"]["tensors"][0]["key"] == "policy"
    assert [part["name"] for part in packed["policy"]["tensors"][0]["parts"]] == ["first", "second"]
    with pytest.raises(ValueError, match="policy.*width"):
        table.contract({"policy": torch.zeros(2, 5)}, action_dim=3, basis={})


def test_catalog_matches_all_roles_in_one_record() -> None:
    from dextrah.program.obs_layout import check_observation_contract, observation_catalog

    table = RoleObs(policy=LAYOUT, critic=LAYOUT)
    first = table.contract(
        {"policy": torch.zeros(2, 6), "critic": torch.zeros(2, 6)},
        action_dim=3,
        basis={},
    )
    second = table.contract(
        {
            "policy": torch.zeros(2, 6, dtype=torch.float64),
            "critic": torch.zeros(2, 6, dtype=torch.float64),
        },
        action_dim=3,
        basis={},
    )
    catalog = observation_catalog(first)
    catalog["records"].update(observation_catalog(second)["records"])
    roles = {"policy": "policy", "critic": "critic"}
    check_observation_contract(second, catalog, roles=roles, source="checkpoint")
    teacher = RoleObs(teacher=LAYOUT).contract(
        {"teacher": torch.zeros(2, 6, dtype=torch.float64)}, action_dim=3, basis={}
    )
    check_observation_contract(
        teacher,
        catalog,
        roles={"teacher": "policy"},
        source="teacher",
    )
    mixed = {"policy": first["policy"], "critic": second["critic"]}
    with pytest.raises(ValueError, match="checkpoint.*mismatch"):
        check_observation_contract(mixed, catalog, roles=roles, source="checkpoint")
    with pytest.raises(ValueError, match="missing.*teacher"):
        check_observation_contract(first, catalog, roles={"policy": "teacher"}, source="checkpoint")
    with pytest.raises(ValueError, match="roles"):
        check_observation_contract(first, catalog, roles={}, source="checkpoint")


@pytest.mark.parametrize("change", ["order", "key", "dtype", "shape", "basis"])
def test_contract_rejects_structural_changes(change: str) -> None:
    from dextrah.program.obs_layout import check_observation_contract, observation_catalog

    table = RoleObs(
        policy=ObsLayout(
            "label",
            (
                ObsPart("joint_pos", 3, basis=("joints",)),
                ObsPart("image", None, kind="vision"),
            ),
        )
    )
    record = table.contract(
        {"policy": {"joint_pos": torch.zeros(2, 3), "image": torch.zeros(2, 3, 4, 5)}},
        action_dim=3,
        basis={"joints": ["a", "b", "c"]},
    )
    changed = deepcopy(record)
    tensors = changed["policy"]["tensors"]
    if change == "order":
        tensors.reverse()
    elif change == "key":
        tensors[0]["key"] = "other_joint_pos"
    elif change == "dtype":
        tensors[0]["dtype"] = "float64"
    elif change == "shape":
        tensors[1]["shape"] = [3, 5, 4]
    elif change == "basis":
        tensors[0]["parts"][0]["basis"]["joints"] = ["c", "b", "a"]
    else:
        raise AssertionError(change)
    with pytest.raises(ValueError, match="policy.*tensors"):
        check_observation_contract(
            record, observation_catalog(changed), roles={"policy": "policy"}, source="checkpoint"
        )


def test_catalog_requires_structural_records_and_integrity() -> None:
    from dextrah.program.obs_layout import observation_catalog, validate_observation_catalog

    with pytest.raises(ValueError, match="structural observation contract"):
        validate_observation_catalog(None, source="old checkpoint")
    with pytest.raises(ValueError, match="version"):
        validate_observation_catalog({"version": 2, "records": {}}, source="checkpoint")
    with pytest.raises(ValueError, match="records"):
        validate_observation_catalog({"version": 1, "records": {}}, source="checkpoint")
    record = RoleObs(policy=LAYOUT).contract(
        {"policy": torch.zeros(2, 6)},
        action_dim=3,
        basis={},
    )
    catalog = observation_catalog(record)
    saved = next(iter(catalog["records"].values()))
    saved["policy"]["tensors"][0]["dtype"] = "float64"
    with pytest.raises(ValueError, match="digest"):
        validate_observation_catalog(catalog, source="checkpoint")


@pytest.mark.parametrize(
    "changed",
    [
        replace(LAYOUT, parts=PARTS[::-1]),
        replace(LAYOUT, parts=(replace(PARTS[0], name="renamed"), PARTS[1])),
        replace(LAYOUT, parts=(replace(PARTS[0], width=4), PARTS[1])),
        replace(LAYOUT, parts=(ObsPart("first", None, kind="vision"), PARTS[1])),
    ],
)
def test_role_tables_require_identical_layouts(changed: ObsLayout) -> None:
    live = RoleObs(policy=LAYOUT, critic=LAYOUT)
    incoming = RoleObs(policy=LAYOUT, critic=changed)
    message = r"cannot change the live observation role table; differing roles: \['critic'\]"
    with pytest.raises(ValueError, match=message):
        incoming.check_compatible(live)
    with pytest.raises(ValueError, match=message):
        live.check_compatible(incoming)


def test_role_tables_report_all_added_and_removed_roles() -> None:
    live = RoleObs(policy=LAYOUT, critic=LAYOUT)
    incoming = RoleObs(policy=LAYOUT, teacher=LAYOUT)
    with pytest.raises(ValueError) as error:
        incoming.check_compatible(live)
    assert str(error.value) == (
        "cannot change the live observation role table; differing roles: ['critic', 'teacher']"
    )


def test_undeclared_concatenation_is_refused() -> None:
    with pytest.raises(ValueError, match="role 'policy'.*producer does not declare"):
        RoleObs(policy=LAYOUT).check({"policy": packed_ref(None)})


def test_packer_marker_does_not_authorize_other_outputs() -> None:
    ref = packed_ref()
    with pytest.raises(ValueError, match="role 'policy'"):
        RoleObs(policy=LAYOUT).check({"policy": TensorRef(ref.node, "other")})


def test_nonpacker_cannot_supply_a_multichannel_layout(refs: tuple[TensorRef, TensorRef]) -> None:
    with pytest.raises(ValueError, match="role 'policy'.*producer does not declare"):
        RoleObs(policy=LAYOUT).check({"policy": refs[0]})


@pytest.mark.parametrize(("role", "width"), [("policy", 32), ("critic", 4)])
def test_one_tensor_accepts_its_producers_declared_channel(role: str, width: int) -> None:
    layout = ObsLayout("code", (ObsPart(role, width),))
    RoleObs(**{role: layout}).check({role: code_ref(role)})


@pytest.mark.parametrize("role", ["policy", "critic"])
def test_one_tensor_rejects_a_width_its_producer_does_not_declare(role: str) -> None:
    layout = ObsLayout("wrong_code", (ObsPart(role, 99),))
    with pytest.raises(ValueError, match=f"role '{role}'.*layout 'wrong_code'"):
        RoleObs(**{role: layout}).check({role: code_ref(role)})


def test_same_named_tensor_without_a_declaration_is_refused(
    refs: tuple[TensorRef, TensorRef],
) -> None:
    with pytest.raises(ValueError, match="role 'policy'.*producer does not declare"):
        RoleObs(policy=ObsLayout("code", (ObsPart("policy", 3),))).check({"policy": refs[0]})


def test_one_tensor_cannot_impersonate_another_channel(refs: tuple[TensorRef, TensorRef]) -> None:
    with pytest.raises(ValueError, match="role 'policy'.*producer does not declare"):
        RoleObs(policy=ObsLayout("code", (ObsPart("policy", 3),))).check({"policy": refs[0]})


def test_named_layout_accepts_matching_channels(refs: tuple[TensorRef, TensorRef]) -> None:
    RoleObs(policy=LAYOUT).check({"policy": dict(zip(LAYOUT.names, refs))})


@pytest.mark.parametrize("names", [("second", "first"), ("first",), ("first", "second", "extra")])
def test_named_channel_order_and_membership_stay_strict(
    refs: tuple[TensorRef, TensorRef], names: tuple[str, ...]
) -> None:
    with pytest.raises(ValueError, match="role 'policy'.*layout 'actor'"):
        RoleObs(policy=LAYOUT).check({"policy": dict.fromkeys(names, refs[0])})


@pytest.mark.parametrize("roles", [{}, {"policy": None, "critic": None}])
def test_missing_or_extra_role_is_refused(roles: dict[str, None]) -> None:
    with pytest.raises(ValueError, match="observation roles differ"):
        RoleObs(policy=LAYOUT).check(roles)


def test_builder_reads_a_declared_role_and_is_refused_a_missing_one() -> None:
    table = RoleObs(policy=LAYOUT)
    assert table.layout("policy") is LAYOUT
    with pytest.raises(
        ValueError,
        match=r"observation roles differ: the layout table declares \['policy'\], the task packs 'critic'",
    ):
        table.layout("critic")


class _SourceWithoutDeclarations(ComputeNode, ObsSource):
    def __init__(self, cfg: "_SourceWithoutDeclarationsCfg") -> None:
        self.code = OutTensor()

    def compute(self) -> None:
        self.code = torch.zeros(self.info.num_envs, 3)


@dataclass(kw_only=True)
class _SourceWithoutDeclarationsCfg(NodeCfg):
    class_type = _SourceWithoutDeclarations


def test_source_marker_without_declarations_is_refused() -> None:
    with build("undeclared_source"):
        ref = _SourceWithoutDeclarationsCfg().make().code
    with pytest.raises(ValueError, match="role 'policy'.*producer does not declare"):
        RoleObs(policy=ObsLayout("code", (ObsPart("policy", 3),))).check({"policy": ref})


@pytest.mark.parametrize("tensor_first", [False, True])
def test_tensor_and_dict_roles_cannot_rebind_one_learner_channel(
    refs: tuple[TensorRef, TensorRef], tensor_first: bool
) -> None:
    roles = [("critic", ObsLayout("critic", (ObsPart("policy", 3),))), ("policy", LAYOUT)]
    if tensor_first:
        roles.reverse()
    with pytest.raises(ValueError, match="channel 'policy'.*role"):
        RoleObs(**dict(roles)).check({"policy": packed_ref(), "critic": {"policy": refs[0]}})


def test_tensor_and_dict_roles_can_share_the_same_learner_channel(
    refs: tuple[TensorRef, TensorRef],
) -> None:
    teacher = packed_ref()
    RoleObs(
        policy=ObsLayout("student", (ObsPart("state", 3), ObsPart("teacher", 6))), teacher=LAYOUT
    ).check({"policy": {"state": refs[0], "teacher": teacher}, "teacher": teacher})


@pytest.mark.parametrize("named", [False, True])
def test_role_requires_tensor_refs(named: bool) -> None:
    value = torch.zeros(2, 3)
    emitted = {"first": value, "second": value} if named else value
    with pytest.raises(TypeError, match="role 'policy'.*tensor read"):
        RoleObs(policy=LAYOUT).check({"policy": emitted})


def test_role_table_accepts_only_layouts() -> None:
    with pytest.raises(TypeError, match="role 'policy': expected an ObsLayout, got ObsPart"):
        RoleObs(policy=ObsPart("policy", 3))


@pytest.mark.parametrize("action_dim", [11, 23])
def test_action_width_sets_offsets(action_dim: int) -> None:
    layout = ObsLayout(
        "policy",
        (
            ObsPart("image", None, kind="vision"),
            ObsPart("goal", 3),
            ObsPart("last_actions", ACTION_DIM),
            ObsPart("position", 3),
        ),
    )
    assert layout.offsets(action_dim=action_dim) == {
        "goal": (0, 3),
        "last_actions": (3, 3 + action_dim),
        "position": (3 + action_dim, 6 + action_dim),
    }
    assert layout.width(action_dim=action_dim) == 6 + action_dim


@pytest.mark.parametrize("dims", [{}, {"joints": 23}, {"action_dim": 23, "joints": 23}])
def test_action_width_requires_exact_dimension(dims: dict[str, int]) -> None:
    layout = ObsLayout("policy", (ObsPart("last_actions", ACTION_DIM),))
    with pytest.raises(ValueError, match="needs dims.*action_dim"):
        layout.offsets(**dims)


def test_fixed_layout_refuses_unused_action_width() -> None:
    with pytest.raises(ValueError, match=r"needs dims \[\]"):
        LAYOUT.offsets(action_dim=23)


def test_unknown_width_is_refused() -> None:
    with pytest.raises(ValueError, match="state channel 'position': unknown width 'joints'"):
        ObsPart("position", "joints")


@pytest.mark.parametrize("width", [True, False])
def test_bool_width_is_refused(width: bool) -> None:
    with pytest.raises(ValueError, match=f"state channel 'position': unknown width {width}"):
        ObsPart("position", width)


def code_ref(role: str) -> TensorRef:
    width = {"policy": 32, "critic": 4}[role]
    with build("declared_channel"):
        value = external("value", shape=(2, width))
        node = ObsPackerNodeCfg(parts=(ObsPart(role, width),)).make(**{role: value})
        ref = node.out
    return ref
