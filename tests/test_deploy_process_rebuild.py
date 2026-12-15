"""Deploy-mode rebuild of the REAL DistillLiftTask — no Isaac Lab.

Three deploy builds of the same builder code:

- UNION (policy ∪ fabric members): the single-process training-parity
  variant — every deployable node real, sim sources pinned. This is the
  reference run (a full driven build needs the sim; the union build IS
  the deployed single process).
- FABRIC process and POLICY process: the deployment plan's split. Each is driven by the
  cut streams recorded from the union run (zero-latency transport) and
  must reproduce the union's outputs BITWISE — the split relaxes ordering
  only at the declared cuts, never inside a process. The fabric ports are
  held to the measured fabric-atomics flip per port, with a margin
  (FABRIC_NOISE_MEASURED_MAX, FABRIC_NOISE_MARGIN), until fabrics-sim's
  collision kernels are order-fixed.

The tick contract (prototype of the deploy runtime): apply inputs
(copy_ into pinned cut buffers + touch, external.set for driver inputs)
→ run ALL training hooks in canonical order — "step the env"; non-member
slices execute as dead code (inert no-ops, absorbing sentinels) —
→ resolve the plan's output ports.

PLAN below is the hand-written name-form artifact for DistillLiftTask —
at training time export_deployment_plan() produces it (structure verified
against task/deploy_plan.py's standard_robot_plan).

Requires CUDA (the global fabric adapter integrates on GPU only).
"""

import importlib.util
import math
import sys

import pytest
import torch

torch.cuda.is_available() or pytest.skip("global fabric requires CUDA", allow_module_level=True)

from dex_tensors import engine  # noqa: E402
from dex_tensors.engine import DeployBuild, InertNode, pin, touch  # noqa: E402

from dextrah.envs.kuka_allegro.lift.obs_layouts import KA_LIFT_STUDENT  # noqa: E402

DEV = "cuda:0"
T = 3  # cycles

# The fabric-atomics noise floor. fabrics-sim's collision-response kernels
# (`body_sphere_3d_repulsion.py`: `env_collision_response`,
# `self_collision_response`) sum per-mesh / per-pair terms with
# `wp.atomic_add`, so float32 summation order varies launch to launch and two
# fabric evaluations on identical inputs are not bitwise. A kernel-level bound
# on the acceleration / metric difference, 3.9e-3, integrated through the
# fabric timestep dt into the velocity (× dt) and position (× dt²) ports, is
# 200–1000× what the flip produces in these two tests, so the bound is the
# flip as measured, per port, times FABRIC_NOISE_MARGIN.
#
# Measured at this module's shape — 4 envs, T = 3 ticks, dt = 1/60 (the
# fabric timestep), on RTX 6000 Ada, the split and capture tests gave
# these maximum differences — fabric_qdd 8.58e-6, fabric_qd 1.49e-7,
# joint_vel_target 2.98e-7, fabric_q = joint_pos_target 9.31e-10 (2⁻³⁰, one
# ulp of a small position at tick 1). The dt integration the kernel bound
# used predicts the shape of these: 8.6e-6 × dt = 1.4e-7 is fabric_qd, the
# velocity target carries one more rounding (× 2), and × dt² = 2.4e-9 sits
# above the position's 9.3e-10 — within 2× either way, so each port is
# bounded by its own measured maximum (an integrated prediction 2× under the
# velocity target would leave it half the margin of the others).
#
# Valid for that shape only: the helper refuses another dt; T and the env
# count are this module's. Temporary: the fabrics-sim collision kernels are
# being order-fixed; when that lands the two fabric assertions go back to
# `torch.equal`. The policy ports stay bitwise (test_policy_process_bitwise).
FABRIC_NOISE_MEASURED_DT = 1.0 / 60.0
FABRIC_NOISE_MEASURED_MAX = {
    "fabric_qdd": 8.6e-6,
    "fabric_qd": 1.5e-7,
    "joint_vel_target": 3.0e-7,
    "fabric_q": 9.4e-10,
    "joint_pos_target": 9.4e-10,
}
FABRIC_NOISE_MARGIN = 10.0


PLAN = {
    "graph": "lift_distill",
    "entry_order": [
        "pre_physics_step",
        "apply_action",
        "get_dones",
        "get_rewards",
        "get_observations",
    ],
    "processes": {
        "policy": {
            "members": [
                "action_mapping",
                "fk_noisy",
                "last_actions",
                "left_image_preproc",
                "nominal_delta_noisy",
                "right_image_preproc",
            ],
            "inputs": {
                "q": "noise_q.out",
                "qd": "noise_qd.out",
                "img_left_raw": "left_camera.img_left_raw",
                "img_right_raw": "right_camera.img_right_raw",
                "nominal_q": "constants.arm_0_nominal_joint_pos",
                "nominal_fk": "fk_nominal.arm_0_nominal_pos",
                "fabric_q": "fabric.fabric_q",
                "policy_actions": "policy_actions",
            },
            "outputs": {
                "img_left": "left_image_preproc.out",
                "img_right": "right_image_preproc.out",
                "arm_0_fk_pos_noisy": "fk_noisy.arm_0_pos",
                "nominal_delta_noisy": "nominal_delta_noisy.out",
                "last_actions": "last_actions.last_actions",
                "arm_target": "action_mapping.arm_target",
                "hand_target": "action_mapping.hand_target",
            },
            "entries": ["pre_physics_step"],
        },
        "fabric": {
            "members": ["fabric", "fabric_targets"],
            "inputs": {
                "arm_target": "action_mapping.arm_target",
                "hand_target": "action_mapping.hand_target",
                "damping": "adr.fabric_params_damping_gain",
                "arm_speed_scale": "adr.fabric_params_arm_speed_scale",
                "hand_speed_scale": "adr.fabric_params_hand_speed_scale",
                "vel_factor": "adr.pd_targets_velocity_target_factor",
                "q_seed": "noise_q.out",
                "table_transforms": "table.table_transforms",
                "env_origins": "articulation.env_origins",
            },
            "outputs": {
                "joint_pos_target": "fabric_targets.joint_pos_target",
                "joint_vel_target": "fabric_targets.joint_vel_target",
                "fabric_q": "fabric.fabric_q",
                "fabric_qd": "fabric.fabric_qd",
                "fabric_qdd": "fabric.fabric_qdd",
            },
            "entries": ["pre_physics_step"],
        },
    },
}

# sim-side sources (the union build's boundary = the sim/robot devices +
# the frozen curriculum) — everything here is pinned, never computed
SIM_CUTS = (
    "noise_q.out",
    "noise_qd.out",
    "left_camera.img_left_raw",
    "right_camera.img_right_raw",
    "constants.arm_0_nominal_joint_pos",
    "fk_nominal.arm_0_nominal_pos",
    "adr.fabric_params_damping_gain",
    "adr.fabric_params_arm_speed_scale",
    "adr.fabric_params_hand_speed_scale",
    "adr.pd_targets_velocity_target_factor",
    "table.table_transforms",
    "articulation.env_origins",
)


def _env():
    sys.path.insert(0, "tests")
    from dextrah.robots.kuka_allegro import constants as ka
    from tests.program.fakes import _fake_distill_env

    env = _fake_distill_env()
    env.cfg.sim.device = DEV
    env.cfg.hand_pca_eigenvectors = ka.HAND_PCA_EIGENVECTORS
    env.cfg.hand_pca_offset = ka.HAND_PCA_OFFSET
    return env


def _build(members, name):
    from dextrah.tasks.lift import DistillLiftTask, Info

    env = _env()
    n = env.cfg.scene.num_envs
    spec = DeployBuild(name, members)
    with engine.build("lift_distill", profile=env.profile, info=Info(n, DEV), deploy=spec) as g:
        task = DistillLiftTask(env, obs=KA_LIFT_STUDENT)
    return g, task, env


def _seed_cuts(g, n, h, w):
    torch.manual_seed(0)
    vals = {
        "noise_q.out": torch.zeros(n, 23, device=DEV),
        "noise_qd.out": torch.zeros(n, 23, device=DEV),
        "left_camera.img_left_raw": torch.zeros(n, h, w, 3, dtype=torch.uint8, device=DEV),
        "right_camera.img_right_raw": torch.zeros(n, h, w, 3, dtype=torch.uint8, device=DEV),
        "constants.arm_0_nominal_joint_pos": torch.rand(n, 23, device=DEV) * 0.1,
        "fk_nominal.arm_0_nominal_pos": torch.rand(n, 15, device=DEV),
        "adr.fabric_params_damping_gain": torch.tensor(10.0, device=DEV),
        "adr.fabric_params_arm_speed_scale": torch.tensor(1.0, device=DEV),
        "adr.fabric_params_hand_speed_scale": torch.tensor(1.0, device=DEV),
        "adr.pd_targets_velocity_target_factor": torch.tensor(1.0, device=DEV),
        "table.table_transforms": torch.tensor(
            [[0.5, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]], device=DEV
        ).repeat(n, 1),
        "articulation.env_origins": torch.zeros(n, 3, device=DEV),
    }
    bufs = {}
    for key, v in vals.items():
        bufs[key] = v.clone()
        pin(g.ref(key), bufs[key])
    return bufs


def _sim_stream(n, h, w, t):
    """Per-tick synthetic device inputs (deterministic in t)."""
    gen = torch.Generator(device="cpu").manual_seed(100 + t)
    return {
        "noise_q.out": (torch.rand(n, 23, generator=gen) * 0.5).to(DEV),
        "noise_qd.out": (torch.rand(n, 23, generator=gen) - 0.5).to(DEV),
        "left_camera.img_left_raw": torch.randint(
            0, 255, (n, h, w, 3), generator=gen, dtype=torch.uint8
        ).to(DEV),
        "right_camera.img_right_raw": torch.randint(
            0, 255, (n, h, w, 3), generator=gen, dtype=torch.uint8
        ).to(DEV),
    }


def _actions(n, dim, t):
    gen = torch.Generator(device="cpu").manual_seed(200 + t)
    return (torch.rand(n, dim, generator=gen) * 2 - 1).to(DEV)


def _resolve(g, key):
    node_name, _, attr = key.rpartition(".")
    return getattr(g.nodes[node_name], attr)


def _assert_within_fabric_floor(got, ref, port, dt, what):
    """A fabric output `port` against the union reference, within
    FABRIC_NOISE_MARGIN times the fabric-atomics flip measured for that port
    (FABRIC_NOISE_MEASURED_MAX, see there) — at the fabric timestep it was
    measured at; another `dt` means another measurement, not a scaled bound."""
    assert math.isclose(dt, FABRIC_NOISE_MEASURED_DT, rel_tol=1e-9), (
        f"{what}: the fabric-atomics bounds were measured at dt = 1/60, the "
        f"fabric runs at dt = {dt}; re-measure the flip at this dt"
    )
    floor = FABRIC_NOISE_MEASURED_MAX[port]
    atol = FABRIC_NOISE_MARGIN * floor
    delta = (got - ref).abs().max().item()
    assert delta <= atol, (
        f"{what}: max |Δ| {delta:.3e} exceeds {FABRIC_NOISE_MARGIN:g}× the "
        f"measured fabric-atomics flip {floor:.1e} on {port} (fabrics-sim "
        f"collision-kernel atomics; bitwise again once "
        f"fabrics-sim order-fixes the kernels)"
    )


@pytest.mark.parametrize("port", sorted(FABRIC_NOISE_MEASURED_MAX))
def test_fabric_floor_bounds_each_port_at_the_measured_dt(port):
    """The helper admits the measured flip itself and half the bound,
    rejects twice the bound, and refuses a fabric timestep the bounds were
    not measured at."""
    ref = torch.zeros(2, 3)
    measured = FABRIC_NOISE_MEASURED_MAX[port]
    bound = FABRIC_NOISE_MARGIN * measured
    dt = FABRIC_NOISE_MEASURED_DT
    _assert_within_fabric_floor(torch.full_like(ref, measured), ref, port, dt, "the flip")
    _assert_within_fabric_floor(torch.full_like(ref, 0.5 * bound), ref, port, dt, "inside")
    with pytest.raises(AssertionError, match="exceeds 10× the measured"):
        _assert_within_fabric_floor(torch.full_like(ref, 2.0 * bound), ref, port, dt, "outside")
    with pytest.raises(AssertionError, match="measured at dt = 1/60"):
        _assert_within_fabric_floor(ref, ref, port, 1.0 / 120.0, "other dt")


def _run_all_entries(task, action):
    """One deploy tick's hook sequence: every training hook, canonical
    order. Non-member slices are dead code; returns are discarded."""
    task.pre_physics_step(action)
    task.apply_action()
    task.get_dones()
    task.get_rewards()
    task.get_observations()


@pytest.fixture(scope="module")
def union_run():
    """The reference: single-process union, driven T cycles."""
    members = set(PLAN["processes"]["policy"]["members"]) | set(
        PLAN["processes"]["fabric"]["members"]
    )
    g, task, env = _build(members, "union")
    if importlib.util.find_spec("isaaclab") is None:
        # Isaac-independence proven where isaaclab isn't installed (the
        # deploy container run); isaac-ful venvs import it via guards
        assert "isaaclab" not in sys.modules
    assert all(isinstance(camera, InertNode) for camera in task.vision.cameras.values())
    assert isinstance(task.articulation, InertNode)
    n = env.cfg.scene.num_envs
    left = env.cfg.cameras["left"]
    h, w = left.img_height, left.img_width
    from dextrah.robots.base import create_action_layout

    dim = create_action_layout(env.profile).total_dim
    bufs = _seed_cuts(g, n, h, w)
    g.reset()
    out_keys = {p: dict(PLAN["processes"][p]["outputs"]) for p in ("policy", "fabric")}
    rec = []
    for t in range(T):
        for key, v in _sim_stream(n, h, w, t).items():
            bufs[key].copy_(v)
            touch(g.ref(key))
        _run_all_entries(task, _actions(n, dim, t))
        row = {"action": _actions(n, dim, t)}
        for proc, keys in out_keys.items():
            for port, key in keys.items():
                row[f"{proc}/{port}"] = _resolve(g, key).clone()
        rec.append(row)
    return {"rec": rec, "n": n, "h": h, "w": w, "dim": dim}


class TestSplitParity:
    def test_fabric_process_bitwise(self, union_run):
        n, h, w = union_run["n"], union_run["h"], union_run["w"]
        ports = PLAN["processes"]["fabric"]
        g, task, env = _build(set(ports["members"]), "fabric")
        assert isinstance(task.action_mapping, InertNode)
        dt = task.fabric.cfg.dt
        bufs = _seed_cuts(g, n, h, w)
        # transported cuts: the policy process's targets
        tgt = {}
        for port in ("arm_target", "hand_target"):
            key = ports["inputs"][port]
            first = union_run["rec"][0][f"policy/{port}"]
            tgt[port] = torch.zeros_like(first)
            pin(g.ref(key), tgt[port])
        g.reset()
        for t, row in enumerate(union_run["rec"]):
            for key, v in _sim_stream(n, h, w, t).items():
                if key in bufs:
                    bufs[key].copy_(v)
                    touch(g.ref(key))
            for port in tgt:
                tgt[port].copy_(row[f"policy/{port}"])
                touch(g.ref(ports["inputs"][port]))
            _run_all_entries(task, torch.zeros(union_run["rec"][0]["action"].shape, device=DEV))
            for port, key in ports["outputs"].items():
                got = _resolve(g, key)
                _assert_within_fabric_floor(
                    got, row[f"fabric/{port}"], port, dt, f"tick {t} port {port}"
                )

    def test_policy_process_bitwise(self, union_run):
        n, h, w = union_run["n"], union_run["h"], union_run["w"]
        ports = PLAN["processes"]["policy"]
        g, task, env = _build(set(ports["members"]), "policy")
        assert isinstance(task.fabric, InertNode)
        bufs = _seed_cuts(g, n, h, w)
        # transported cut: the fabric process's readback
        fabric_q_key = ports["inputs"]["fabric_q"]
        fabric_q = torch.zeros_like(union_run["rec"][0]["fabric/fabric_q"])
        pin(g.ref(fabric_q_key), fabric_q)
        g.reset()
        for t, row in enumerate(union_run["rec"]):
            for key, v in _sim_stream(n, h, w, t).items():
                bufs[key].copy_(v)
                touch(g.ref(key))
            fabric_q.copy_(row["fabric/fabric_q"])
            touch(g.ref(fabric_q_key))
            _run_all_entries(task, row["action"])
            for port, key in ports["outputs"].items():
                got = _resolve(g, key)
                assert torch.equal(got, row[f"policy/{port}"]), f"tick {t} port {port}"


class TestAudit:
    def test_cycle_audit_per_process(self, union_run):
        n, h, w = union_run["n"], union_run["h"], union_run["w"]
        ports = PLAN["processes"]["fabric"]
        g, task, env = _build(set(ports["members"]), "fabric")
        program = task.program(g)
        _seed_cuts(g, n, h, w)
        for port in ("arm_target", "hand_target"):
            first = union_run["rec"][0][f"policy/{port}"]
            pin(g.ref(ports["inputs"][port]), torch.zeros_like(first))
        g.reset()
        _run_all_entries(task, torch.zeros_like(union_run["rec"][0]["action"]))
        program.assert_cycle_complete()  # fabric stepped exactly once;
        # sim_tick/wrench/dwell (non-members) membership-filtered out


class TestCapture:
    def test_fabric_tick_captured_replay_bitwise(self, union_run):
        """The whole fabric-process tick as ONE CUDA graph: warmup+record
        at startup (post-reset re-seed), then per-tick = copy_ inputs into
        pinned buffers -> replay -> read raw output buffers. Must match
        the eager union reference within the measured fabric-atomics flip
        per port (FABRIC_NOISE_MEASURED_MAX × FABRIC_NOISE_MARGIN; bitwise
        again once fabrics-sim order-fixes its collision kernels)."""
        from dex_tensors.engine import capture_tick

        n, h, w = union_run["n"], union_run["h"], union_run["w"]
        ports = PLAN["processes"]["fabric"]
        g, task, env = _build(set(ports["members"]), "fabric")
        dt = task.fabric.cfg.dt
        _seed_cuts(g, n, h, w)
        tgt = {}
        for port in ("arm_target", "hand_target"):
            first = union_run["rec"][0][f"policy/{port}"]
            tgt[port] = torch.zeros_like(first)
            pin(g.ref(ports["inputs"][port]), tgt[port])
        act_stage = torch.zeros(union_run["rec"][0]["action"].shape, device=DEV)
        cut_keys = list(ports["inputs"].values())
        out_keys = list(ports["outputs"].values())

        def tick():
            for key in cut_keys:  # record-time staleness; free on replay
                touch(g.ref(key))
            _run_all_entries(task, act_stage)
            for key in out_keys:
                _resolve(g, key)

        g.reset()
        cap = capture_tick(tick, device=DEV)
        g.reset()  # re-seed state in place; the recording survives
        for t, row in enumerate(union_run["rec"]):
            for port, buf in tgt.items():
                buf.copy_(row[f"policy/{port}"])  # no touch: replay mode
            cap.replay()
            for port, key in ports["outputs"].items():
                got = g.buffer(key)
                _assert_within_fabric_floor(
                    got, row[f"fabric/{port}"], port, dt, f"tick {t} port {port}"
                )
