"""The robot side's Kit-free stand-in for the program env, and its frozen ports.

``program_scaffold`` rebuilds the env cfg a run trained on without Isaac Lab:
the registered task's cfg, the run's recorded ``env_hydra_args.txt`` tokens
applied the way the dex-rl host applies them, then the protocol's pre-record
lifecycle (``validate_program_cfg``, ``freeze``). Episode timing derives from
that cfg. ``resolve_frozen_statics`` pins each frozen port of a plan process
from the plan's nominal or the checkpoint sidecar, and raises naming the port
and the true cause otherwise.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import SimpleNamespace

    import torch

    from dextrah.deployment.checkpoint_metadata import CheckpointMetadata
    from dextrah.envs.program_env_cfg import ProgramEnvCfg
    from dextrah.program.deploy import Process


class ScaffoldError(ValueError):
    """Recorded env tokens the scaffold cannot apply to the task cfg."""


class FrozenPortError(RuntimeError):
    """A frozen port neither the plan nor the checkpoint sidecar pins."""


def program_scaffold(task: str, device: str, env_hydra_args: Sequence[str]) -> SimpleNamespace:
    """The env stand-in a robot process builds its deploy program on.

    Args:
        task: the program task id the run trained.
        device: the torch device the process runs on.
        env_hydra_args: the run's recorded env tokens (``env_hydra_args.txt``).

    Returns:
        ``cfg`` (validated and frozen; one env on ``device``), ``profile``,
        ``num_envs`` (1), ``device``, ``episode_length_buf``,
        ``max_episode_length`` and ``step_dt`` (the control period, seconds).

    Raises:
        ScaffoldError: a token is not an env token, selects a preset by path (only Isaac Lab's
            resolver can honour that), or names a field the cfg does not declare or
            a launch override may not change.
        ValueError: the overridden cfg fails ``validate_program_cfg``.
        TypeError: ``task`` is not a program task.
    """
    import math
    from types import SimpleNamespace

    import gymnasium as gym
    import torch
    from dex_rl.utils.dex_rl_cfg import apply_overrides

    import dextrah.envs
    from dextrah.compat.isaaclab_cfg import resolve_presets
    from dextrah.deployment.artifacts import split_env_hydra_args
    from dextrah.envs.program_env_cfg import freeze, validate_program_cfg
    from dextrah.robots.base import RobotProfile
    from dextrah.training.env_overrides import env_override_key_problems

    dextrah.envs.register_task(task)
    cfg = gym.spec(task).kwargs["env_cfg_entry_point"]()
    try:
        selected, overrides = split_env_hydra_args(list(env_hydra_args))
    except ValueError as exc:
        raise ScaffoldError(f"{task}: {exc}") from exc
    preset_paths = [token for token in overrides if _selects_preset(cfg, token)]
    if preset_paths:
        raise ScaffoldError(
            f"{task}: {preset_paths} select a preset by path, which only Isaac "
            f"Lab's resolver honours — the Kit-free scaffold resolves presets "
            f"by name (presets=<name>)"
        )
    cfg = resolve_presets(cfg, selected)
    # apply_overrides creates a missing dict key silently: check every path
    # against the resolved cfg first, as the training entry did.
    problems = env_override_key_problems(cfg, overrides)
    if problems:
        raise ScaffoldError(
            f"{task}: recorded env overrides the task cfg refuses:\n  " + "\n  ".join(problems)
        )
    apply_overrides(cfg, overrides, "env")
    cfg.scene.num_envs = 1
    cfg.sim.device = device
    validate_program_cfg(cfg)
    freeze(cfg)
    profile = RobotProfile(cfg.profile_cfg)
    profile.load_model()
    step_dt = cfg.sim.dt * cfg.decimation
    return SimpleNamespace(
        cfg=cfg,
        profile=profile,
        num_envs=1,
        device=device,
        episode_length_buf=torch.zeros(1, dtype=torch.long, device=device),
        # DirectRLEnv.max_episode_length
        max_episode_length=math.ceil(cfg.episode_length_s / step_dt),
        step_dt=step_dt,
    )


def _selects_preset(cfg: ProgramEnvCfg, token: str) -> bool:
    """Whether ``env.<path>=<name>`` names a preset holder of the raw cfg."""
    from dextrah.compat.isaaclab_cfg import PresetCfg

    obj: Any = cfg
    for part in token.partition("=")[0].lstrip("+~-").split(".")[1:]:
        if isinstance(obj, PresetCfg):
            return False  # a field of the resolved leaf
        # a missing segment is no preset; env_override_key_problems names it
        obj = obj.get(part) if isinstance(obj, dict) else getattr(obj, part, None)
    return isinstance(obj, PresetCfg)


def resolve_frozen_statics(
    proc_plan: dict[str, Any],
    process: str,
    meta: CheckpointMetadata | None,
    sidecar: str | None,
    device: str,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Pin values for the process's frozen ports, attributing each source.

    Resolution order per port: a plan-declared nominal (a machine fact of
    the cell, versioned with the plan — never a random training draw),
    else the checkpoint-metadata sidecar snapshot. Raises with the TRUE
    cause otherwise: no sidecar at all, a save-time resolution failure
    the sidecar recorded (``frozen_ports_errors``), or a genuinely stale
    sidecar predating the port's declaration.

    Returns:
        (static_values, sources): port -> pinned tensor, port -> one of
        ``"plan-nominal"`` | ``"sidecar"``.

    Raises:
        FrozenPortError: a frozen port neither source pins, naming it.
    """
    import torch

    frozen_names = proc_plan["frozen"]
    nominals = proc_plan["frozen_nominals"]
    inputs = proc_plan["inputs"]
    static_values = {}
    sources = {}
    for port in frozen_names:
        if port in nominals:
            static_values[port] = torch.as_tensor(
                nominals[port], dtype=torch.float32, device=device
            )
            sources[port] = "plan-nominal"
            continue
        if meta is None:
            raise FrozenPortError(
                f"MISSING SIDECAR: frozen port {port!r} of process "
                f"{process!r} has no plan nominal, so its value "
                f"must come from the checkpoint-metadata sidecar "
                f"(<ckpt>_meta.pkl) — and none was given. Pass "
                f"--sidecar, or use --policy-run so the run's bundled "
                f"sidecar resolves automatically. Checkpoints without "
                f"sidecars are not deployable; retrain to produce one."
            )
        key = inputs[port] if isinstance(inputs[port], str) else None
        if meta.frozen_ports and key in meta.frozen_ports:
            static_values[port] = torch.as_tensor(meta.frozen_ports[key], device=device)
            sources[port] = "sidecar"
        else:
            reason = (meta.frozen_ports_errors or {}).get(key)
            if reason:
                raise FrozenPortError(
                    f"SIDECAR OMITTED frozen port {port!r} (ref "
                    f"{key!r}) of process {process!r} at SAVE "
                    f"time: {reason}. The training run could not "
                    f"resolve it — fix the task/plan and retrain "
                    f"(this is NOT a stale sidecar)."
                )
            raise FrozenPortError(
                f"STALE SIDECAR: {sidecar} carries no value for frozen "
                f"port {port!r} (ref {key!r}) of process "
                f"{process!r} — the sidecar predates this port's "
                f"declaration. Retrain, or deploy a checkpoint whose "
                f"sidecar matches the running task's plan."
            )
    return static_values, sources


def nominal_speed_refusals(plan: dict[str, Any]) -> list[str]:
    """List robot plan-nominal speeds outside their declared ranges or missing bounds.

    Compare bounds and values in the port dtype, including both endpoints. A fixed
    speed of 0.65 runs as float32 0.6499999761581421. Snapshot speeds and privileged
    processes are exempt; this checks artifact consistency, not artifact authenticity.
    """
    import math
    from collections.abc import Mapping

    import torch

    from dextrah.deployment.program.schema import port_dtype
    from dextrah.program.contract import PORT

    refused = []
    for process, proc in plan["processes"].items():
        if proc["privileged"]:
            continue
        for port in (PORT.ARM_SPEED_SCALE, PORT.HAND_SPEED_SCALE):
            if port not in proc["frozen_nominals"]:
                continue
            dtype = port_dtype(proc["input_dtypes"][port])
            values = torch.as_tensor(proc["frozen_nominals"][port], dtype=dtype).flatten().tolist()
            if "frozen_ranges" in proc and not isinstance(proc["frozen_ranges"], Mapping):
                refused.append(
                    f"{process}.{port}: frozen_ranges must be a mapping of ports to [lo, hi]"
                )
                continue
            if "frozen_ranges" not in proc or port not in proc["frozen_ranges"]:
                refused.append(
                    f"{process}.{port}: the plan carries no declared training range in "
                    "frozen_ranges; re-export the plan from the recorded run"
                )
                continue
            bounds = proc["frozen_ranges"][port]
            if not (
                isinstance(bounds, (list, tuple))
                and len(bounds) == 2
                and all(type(v) in (int, float) and math.isfinite(v) for v in bounds)
                and bounds[0] <= bounds[1]
            ):
                refused.append(
                    f"{process}.{port}: frozen_ranges must carry finite ordered [lo, hi] bounds"
                )
                continue
            lo, hi = torch.as_tensor(bounds, dtype=dtype).tolist()
            outside = [v for v in values if not lo <= v <= hi]
            if outside:
                refused.append(
                    f"{process}.{port}: the plan runs it at {outside}, outside [{lo}, {hi}], the "
                    "declared training range in the plan's frozen_ranges"
                )
    return refused


def check_plan_nominals(
    declared_plan: list[Process], plan_nominals: dict[str, Any], process: str
) -> None:
    """STALE-PLAN GUARD — no silent fallbacks (full-retrain policy).

    The running task's own ``Frozen(ref, nominal=...)`` declarations are
    the source of truth for WHICH ports carry a world-fact nominal. A plan
    JSON that lacks one the code declares is out of date: regenerating it
    is the fix. Substituting the code's value would paper over whatever
    else diverged (digest, memberships, frozen sets) — and on the real
    robot a missing nominal means "this deploy needs the cell's measured
    calibration", not "use the code default".

    Raises:
        ValueError: the plan JSON and the task code disagree about the
            process set, or the plan is missing declared nominals.
    """
    declared = {p.name: p for p in declared_plan}
    if process not in declared:
        raise ValueError(
            f"process {process!r} is not declared by the task's deployment "
            f"plan — the plan JSON and the task code disagree"
        )
    missing = [port for port in declared[process].frozen_nominals if port not in plan_nominals]
    if missing:
        raise ValueError(
            f"STALE PLAN: the running task declares nominals for "
            f"{sorted(missing)} but the plan JSON carries none — "
            f"regenerate the plan (a fallback here would silently pin "
            f"code defaults where the artifact declared nothing)"
        )


def check_plan_tactile(declared_plan: Sequence[Process], plan: dict[str, Any]) -> None:
    """STALE-PLAN GUARD for the TacMap stream: the plan's ``tactile_record`` is the
    running task's.

    The robot's feed and preprocessing follow the record's finger orders, grid step and
    blur while the plant's sensor and the robot's nodes run the task's: a disagreement keeps
    every port shape and the plan digest, and silently feeds the policy maps of
    another sensor setting. Held here, with no deploy-yaml cell needed.

    Raises:
        ValueError: the records differ (each field with both values), or only one
            side declares one.
    """
    records = [p.tactile_record for p in declared_plan if p.tactile_record is not None]
    running = records[0] if records else None
    recorded = plan["tactile_record"] if "tactile_record" in plan else None
    if recorded == running:
        return
    if recorded is None or running is None:
        raise ValueError(
            f"STALE PLAN: the plan's tactile_record is {recorded!r}; the running task's is "
            f"{running!r} — regenerate the plan"
        )
    fields = [
        f"{field}: the plan records {recorded[field]!r}; the running task has {running[field]!r}"
        for field in running
        if recorded[field] != running[field]
    ]
    raise ValueError(
        "STALE PLAN: the tactile_record is not the running task's — regenerate "
        "the plan:\n  " + "\n  ".join(fields)
    )
