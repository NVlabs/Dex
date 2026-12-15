"""python -m dextrah.osmo --profile PROFILE --num_gpus N --workflow_name NAME [...] -- COMMAND

Submit one command to OSMO on Isaac Lab's public image; see dextrah.osmo. Training recipes go
through `python -m dextrah.training.launch`, which submits through the same code.
"""

import argparse
import sys
from pathlib import Path

from dextrah.checkout import check_launch_checkout, checkout_root
from dextrah.osmo import SubmitError
from dextrah.osmo.profile import load_profile
from dextrah.osmo.submit import Job, Submission, submit
from dextrah.osmo.workflow import command_line, parse_link


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, command = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser(prog="python -m dextrah.osmo", description=__doc__)
    parser.add_argument(
        "--profile",
        type=Path,
        required=True,
        help="the site profile (pool, W&B entity, credentials), e.g. configs/osmo/<site>.toml",
    )
    parser.add_argument("--pool", help="OSMO pool (default: the profile's)")
    parser.add_argument("--priority", help="OSMO priority (default: the profile's)")
    parser.add_argument("--cpu", type=int, help="CPUs per job (default: the profile's)")
    parser.add_argument("--memory", help="memory per job, e.g. 200Gi (default: the profile's)")
    parser.add_argument("--storage", help="storage per job, e.g. 512Gi (default: the profile's)")
    parser.add_argument(
        "--exec_timeout",
        help="fail the workflow once it has run this long: a whole number of days, hours or "
        "minutes, e.g. 3d (default: the pool's)",
    )
    parser.add_argument("--num_gpus", type=int, required=True)
    parser.add_argument("--workflow_name", required=True)
    parser.add_argument(
        "--mount",
        action="append",
        default=[],
        metavar="URL:PATH",
        help="stage URL and link it at PATH, relative to /root/dex_ws (repeatable)",
    )
    parser.add_argument(
        "--output",
        metavar="URL:PATH",
        help="link PATH onto the job's output directory, uploaded to URL when the job succeeds",
    )
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        type=Path,
        metavar="PATH",
        help="deliver this file to /tmp/<name> in the container (repeatable)",
    )
    parser.add_argument("--seeds", type=int, default=1, help="submit N jobs named <name>-seed_<i>")
    parser.add_argument(
        "--allow_dirty",
        action="store_true",
        help="submit although tracked files have uncommitted edits (the job runs HEAD)",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the workflows, submit none")
    args = parser.parse_args(argv)
    if not command:
        parser.error("the command goes after --")
    try:
        submission = Submission(
            profile=load_profile(args.profile),
            checkout=checkout_root(),
            jobs=[Job(name=args.workflow_name, command=command_line(command))],
            num_gpus=args.num_gpus,
            pool=args.pool,
            priority=args.priority,
            cpu=args.cpu,
            memory=args.memory,
            storage=args.storage,
            mounts=[parse_link(m, "--mount") for m in args.mount],
            output=parse_link(args.output, "--output") if args.output else None,
            files=args.file,
            seeds=args.seeds,
            exec_timeout=args.exec_timeout,
            allow_dirty=args.allow_dirty,
        )
        return submit(submission, dry_run=args.dry_run)
    except SubmitError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    # The checkout submitted is the one dextrah is imported from: refuse a launch from another.
    check_launch_checkout(Path.cwd())
    sys.exit(main())
