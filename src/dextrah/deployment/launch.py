"""Deploy launcher: one yaml of machine facts, everything else from the run.

Resolves the run's artifacts (cache first, wandb on miss), hard-errors on
anything missing (deployment plan, sidecar, deployment manifest — there are no
fallbacks), then spawns the run's processes; their refusals, commands and the robot
process live in ``dextrah.deployment.program.launch``.

Usage:
    python -m dextrah.deployment.launch --config configs/deploy/program_ka_sim.yaml
    python -m dextrah.deployment.launch --config ... --print-plan
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

import yaml

from dextrah.checkout import check_launch_checkout, checkout_root
from dextrah.deployment.artifacts import (
    ResolvedArtifacts,
    program_run,
    resolve_from_local_dir,
    resolve_from_wandb,
)
from dextrah.deployment.ports import (
    VISER_OPTIONAL_KEYS,
    VISER_PORT_KEYS,
    require_distinct_ports,
)
from dextrah.training.required_values import REQUIRED_MARKER

REQUIRED_KEYS = ("wandb", "plant", "device", "robot_shm", "cameras")
KNOWN_PLANTS = ("sim",)
VISER_KEYS = ("host", *VISER_PORT_KEYS, "publish_hz")
_REPO_ROOT = str(checkout_root())


def _resolve_repo_path(path: str) -> str:
    """Anchor a relative deployment resource path to this checkout."""
    if os.path.isabs(path):
        return path
    return os.path.join(_REPO_ROOT, path)


def tactile_port(cfg: Mapping[str, object], *, path: str | None = None) -> int | None:
    """Validate the optional TacMap block's TCP port and its camera-port collisions (every
    ``cameras`` value is a port)."""
    tactile = cfg.get("tactile")
    if tactile is None:
        return None
    prefix = f"deploy config {path}: " if path is not None else "deploy config: "
    if not isinstance(tactile, dict):
        raise ValueError(f"{prefix}tactile must be a mapping")
    if "port" not in tactile:
        raise ValueError(f"{prefix}tactile lacks required key: port")
    port = tactile["port"]
    if isinstance(port, bool) or not isinstance(port, int) or not 0 < port < 65536:
        raise ValueError(f"{prefix}tactile.port must be an integer TCP port, got {port!r}")
    for key, camera_port in cfg["cameras"].items():
        if camera_port == port:
            raise ValueError(f"{prefix}cameras.{key}: port {port} collides with tactile.port")
    return port


def build_parser() -> argparse.ArgumentParser:
    """The deploy launcher's command line."""
    parser = argparse.ArgumentParser(description="Single-process deploy launcher")
    parser.add_argument(
        "--config",
        required=True,
        type=os.path.abspath,
        help="Deploy yaml (machine facts)",
    )
    parser.add_argument(
        "--print-plan",
        dest="print_plan",
        action="store_true",
        help="Resolve + print the plan, launch nothing",
    )
    parser.add_argument(
        "--mock", action="store_true", help="Robot process runs with zeroed policy_actions"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the sim seed (defaults to the run's recorded effective training seed)",
    )
    parser.add_argument(
        "--lockstep",
        choices=("off", "step"),
        default="off",
        help="Sim plant pacing — off: free-run (default); step: wait for each robot command",
    )
    parser.add_argument(
        "--num_episodes", type=int, default=None, help="Sim plant stops after N episodes"
    )
    parser.add_argument(
        "--num_ticks", type=int, default=None, help="Robot process stops after N ticks"
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Sim plant opens the Kit viewport",
    )
    parser.add_argument(
        "--loop_timing",
        type=int,
        default=None,
        metavar="TICKS",
        help="Robot process prints its loop's per-section wall-clock means every TICKS ticks",
    )
    parser.add_argument(
        "--process",
        choices=("sim", "robot", "viser"),
        default=None,
        help="Run exactly one process (argv translated from "
        "the yaml + resolved artifacts) instead of "
        "spawning this machine's full set",
    )
    parser.add_argument(
        "child_args",
        nargs=argparse.REMAINDER,
        help="Extra flags after '--' forwarded verbatim to the --process child (e.g. -- --no_gui)",
    )
    return parser


def parse_args() -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args()
    if args.child_args and args.child_args[0] == "--":
        args.child_args = args.child_args[1:]
    if args.child_args and args.process is None:
        raise SystemExit("launch: extra child args are only meaningful with --process")
    return args


def load_deploy_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"deploy config {path} lacks required keys: {missing}")
    if cfg["plant"] not in KNOWN_PLANTS:
        raise ValueError(f"deploy config plant={cfg['plant']!r}; expected one of {KNOWN_PLANTS}")
    cameras = cfg["cameras"]
    if not isinstance(cameras, dict):
        raise ValueError(f"deploy config {path}: cameras must be a mapping")
    if "input_resolution" in cameras:
        raise ValueError("cameras.input_resolution is retired; image sizes come from the run")
    tacmap_port = tactile_port(cfg, path=path)
    if "viser" in cfg:
        viser = cfg["viser"]
        if not isinstance(viser, dict):
            raise ValueError(f"deploy config {path}: viser must be a mapping")
        missing = [key for key in VISER_KEYS if key not in viser]
        if missing:
            raise ValueError(f"deploy config {path}: viser lacks required keys: {missing}")
        unknown = [key for key in viser if key not in VISER_KEYS + VISER_OPTIONAL_KEYS]
        if unknown:
            raise ValueError(
                f"deploy config {path}: viser has unknown keys: {unknown}; "
                f"it reads only {list(VISER_KEYS + VISER_OPTIONAL_KEYS)}"
            )
        port_keys = (
            *VISER_PORT_KEYS,
            *(key for key in VISER_OPTIONAL_KEYS if key in viser),
        )
        for key in port_keys:
            value = viser[key]
            if isinstance(value, bool) or not isinstance(value, int) or not 0 < value < 65536:
                raise ValueError(
                    f"deploy config {path}: viser.{key} must be an integer TCP port, got {value!r}"
                )
        ports = {f"viser.{key}": viser[key] for key in port_keys}
        if tacmap_port is not None:
            ports["tactile.port"] = tacmap_port
        require_distinct_ports(ports, context=f"deploy config {path}:")
        if not isinstance(viser["publish_hz"], (int, float)) or isinstance(
            viser["publish_hz"], bool
        ):
            raise ValueError(
                f"deploy config {path}: viser.publish_hz must be numeric, "
                f"got {viser['publish_hz']!r}"
            )
        # Load tensor-backed runtime code only when this optional block needs it.
        from dextrah.deployment.viser_streams import PublishRateGate

        try:
            PublishRateGate.validate_rate(viser["publish_hz"])
        except ValueError as exc:
            raise ValueError(f"deploy config {path}: viser.publish_hz: {exc}") from exc
    return cfg


def resolve_run(cfg: dict) -> ResolvedArtifacts:
    wandb_cfg = cfg["wandb"]
    for key in ("entity", "project", "run"):
        if key not in wandb_cfg:
            raise ValueError(f"deploy config wandb block lacks '{key}'")
        if wandb_cfg[key] == REQUIRED_MARKER:
            raise ValueError(
                f"deploy config wandb.{key} is {REQUIRED_MARKER!r}: name the dex-rl run to deploy"
            )
    cache_root = _resolve_repo_path(cfg.get("cache_root", "wandb_downloads"))
    run_dir = os.path.join(cache_root, wandb_cfg["run"])

    resolved = resolve_from_local_dir(run_dir)
    if resolved is None:
        import wandb

        print(f"[launch] no dex-rl run cache at {run_dir}; resolving from wandb")
        run_path = f"{wandb_cfg['entity']}/{wandb_cfg['project']}/{wandb_cfg['run']}"
        try:
            # Exact run id first (OSMO runs: id == workflow id); a display
            # name carries the agent's wandb_name prefix and only resolves
            # through the name lookup below.
            resolved = resolve_from_wandb(f"id:{run_path}")
        except wandb.errors.CommError as err:
            # CommError also wraps auth/network failures; only a missing run
            # justifies the display-name fallback.
            if "not found" not in str(err).lower():
                raise
            print(f"[launch] no run with id {wandb_cfg['run']!r}; trying display-name prefix")
            resolved = resolve_from_wandb(f"name:{run_path}")

    if not resolved.deployment_plan:
        raise ValueError(
            f"[launch] the run in {resolved.save_dir} carries no deployment_plan.json: "
            "only a program run deploys."
        )
    return program_run(resolved)


def _teardown(
    procs: list[tuple[str, subprocess.Popen]],
    grace_s: float = 0.0,
) -> None:
    """Let exiting children finish, then stop and reap any survivors."""
    if grace_s > 0:
        deadline = time.monotonic() + grace_s
        while any(proc.poll() is None for _, proc in procs):
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    for _, proc in procs:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
    for _, proc in procs:
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    print("[launch] done")


def _supervise(procs: list[tuple[str, subprocess.Popen]]) -> int:
    """Run until any child exits, then tear the rest down.

    Either side finishing ends the deployment (the sim worker exits at
    --num_episodes; the robot at --num_ticks). Returns the first
    finisher's exit code so a crashed child fails the launcher — the
    survivors exit through our own SIGINT, which says nothing about
    the cause.
    """
    interrupted = False
    try:
        while True:
            finished = [(name, proc) for name, proc in procs if proc.poll() is not None]
            if finished:
                break
            time.sleep(0.5)
        for name, proc in finished:
            print(f"[launch] {name} process exited with code {proc.returncode}", flush=True)
        for _, proc in finished:
            if proc.returncode:
                # Shell convention for signal deaths (returncode -N).
                if proc.returncode > 0:
                    return proc.returncode
                return 128 - proc.returncode
        return 0
    except KeyboardInterrupt:
        interrupted = True
        return 0
    finally:
        _teardown(procs, grace_s=5.0 if interrupted else 0.0)


def run_single_process(name: str, cmd: list[str]) -> None:
    """Foreground one child: spawn, forward SIGINT, propagate exit code."""
    print(f"[launch] running {name}: " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    try:
        raise SystemExit(proc.wait())
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise SystemExit(130)


def _launch_program(cfg: dict, resolved: ResolvedArtifacts, args: argparse.Namespace) -> None:
    """A program run: the processes ``program.processes`` names, each built by
    ``program.BUILDERS`` on the launch's transport; the yaml's cell and cameras are held
    against the plan before any spawn (``program.launch_transport``)."""
    from dextrah.deployment.program import launch as program
    from dextrah.deployment.program.schema import load_plan

    plan = load_plan(resolved.deployment_plan)
    program.program_refusals(cfg, args, plan)
    transport = program.launch_transport(cfg, plan, tactile_port(cfg))
    if args.process is not None:
        cmd = program.BUILDERS[args.process](cfg, resolved, args, transport) + args.child_args
        if args.print_plan:
            print(f"[launch] {args.process} cmd: " + " ".join(cmd))
            return
        run_single_process(args.process, cmd)
        return

    cmds = {
        name: program.BUILDERS[name](cfg, resolved, args, transport)
        for name in program.processes(cfg)
    }
    labels = {
        "sim": "sim cmd: ",
        "robot": "robot cmd:  ",
        "viser": "viser cmd:  ",
    }
    if args.print_plan:
        for name, cmd in cmds.items():
            print(f"[launch] {labels[name]}" + " ".join(cmd))
        return
    spawned = {
        "sim": "program sim worker",
        "robot": "program robot process",
        "viser": "Viser observer",
    }
    procs: list[tuple[str, subprocess.Popen]] = []
    try:
        for name, cmd in cmds.items():
            print(f"[launch] spawning {spawned[name]}...", flush=True)
            procs.append((name, subprocess.Popen(cmd)))
    except KeyboardInterrupt:
        _teardown(procs)
        return
    except BaseException:
        _teardown(procs)
        raise
    exit_code = _supervise(procs)
    # every child has exited (_supervise tears the survivors down): one line for the record
    exits = {name: proc.returncode for name, proc in procs}
    print(f"PROGRAM_LAUNCH_EXITS {json.dumps(exits)}", flush=True)
    if exit_code:
        raise SystemExit(exit_code)


def main() -> None:
    args = parse_args()
    cfg = load_deploy_config(args.config)
    resolved = resolve_run(cfg)

    from dextrah.deployment.artifacts import bind_deployment_trees

    # Each child binds again for itself; the parent binds the trees of the processes it starts
    # so a wrong pin set fails before any child boots, and each missing tree is fetched once.
    # A launch that includes the simulator reads every task tree; robot-side processes read
    # only the robot-marked ones.
    robot_trees_only = args.process not in (None, "sim")
    bind_deployment_trees(
        resolved.task,
        resolved.checkpoint,
        resolved.agent_cfg_path,
        robot=robot_trees_only,
    )

    print(f"[launch] run:        {cfg['wandb']['run']}")
    print(f"[launch] plant:      {cfg['plant']}")
    print(f"[launch] checkpoint: {resolved.checkpoint}")

    _launch_program(cfg, resolved, args)


if __name__ == "__main__":
    check_launch_checkout(Path.cwd())
    main()
