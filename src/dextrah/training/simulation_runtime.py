"""Resolve the final config, while keeping Kit's USD startup in a fresh process.

WORKAROUND: loading Dextrah configs imports pip OpenUSD. Starting Isaac Sim
afterwards loads a second native USD library and can segfault. Kit runs therefore
re-exec once with the resolved launcher arguments, start Kit before task imports,
then resolve and validate the config again. Kit-free runs never start Kit or
re-exec. No upstream packages or import paths are patched.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from argparse import Namespace
from contextlib import AbstractContextManager, ExitStack
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg
    from isaaclab.physics.physics_manager_cfg import PhysicsCfg

_BOOTSTRAP_ENV = "DEXTRAH_RESOLVED_KIT_LAUNCH"


def _start_kit(launcher_args: dict[str, Any]) -> AbstractContextManager[PhysicsCfg | None]:
    """Start Kit with resolved arguments, ending the process if it cannot start.

    A failed start can leave Kit half up, and its automatic shutdown at
    interpreter exit can hang on the device that failed: a rank whose GPU could
    not create a CUDA context never exited, and the other ranks of its job waited
    in NCCL setup for a day. Nothing of a half-started Kit is worth closing, so
    the error is reported and the process ends with status 1 at once, which
    torchrun sees and ends the job.
    """
    from isaaclab.app import launch_simulation

    # Start only Kit before task imports. Express the already-resolved Kit viewer
    # choice explicitly so validation of the bootstrap config cannot replace it.
    bootstrap_args = dict(
        launcher_args,
        require_kit=True,
        visualizer=["kit"] if launcher_args["kit_visualizer"] else ["none"],
    )
    # KitLauncher consumes/replaces sys.argv while starting Kit. The
    # application parser still needs the original arguments afterwards.
    application_argv = sys.argv.copy()
    try:
        runtime = launch_simulation(None, bootstrap_args)
        runtime.__enter__()
        return runtime
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        sys.argv = application_argv


class SimulationRuntime(ExitStack):
    """Own the runtime through normal return, early exit, and exceptions."""

    def __init__(self):
        super().__init__()
        self._app = None
        self._prepared_needs_kit: bool | None = None
        self._original_argv = list(sys.orig_argv)
        bootstrap = os.environ.pop(_BOOTSTRAP_ENV, None)
        self._bootstrapped_kit = bootstrap is not None
        if bootstrap is not None:
            self._app = _start_kit(json.loads(bootstrap))
            # KitLauncher's own status-aware atexit handles setup/import failures
            # before the caller's main handler. Registering close() here would
            # run first and mask those failures with its default success status.

    def _close_app(self, exit_code):
        app, self._app = self._app, None
        if app is not None:
            app.__exit__(SystemExit, SystemExit(exit_code), None)

    def close(self, *, exit_code=0):
        """Clean up the runtime before forwarding the caller's status to Kit."""
        try:
            # ExitStack.close dispatches back to self.__exit__, which would
            # close Kit successfully before the explicit exit_code is applied.
            super().__exit__(None, None, None)
        except BaseException:
            exit_code = exit_code or 1
            raise
        finally:
            self._close_app(exit_code)

    def __exit__(self, exc_type, exc, traceback):
        exit_code = 0
        try:
            suppressed = super().__exit__(exc_type, exc, traceback)
            if exc is not None and not suppressed:
                if isinstance(exc, SystemExit):
                    exit_code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
                else:
                    exit_code = 1
            return suppressed
        except BaseException:
            exit_code = 1
            raise
        finally:
            self._close_app(exit_code)

    def prepare(
        self, cfg: DirectRLEnvCfg | ManagerBasedRLEnvCfg, args: Namespace
    ) -> dict[str, Any]:
        """Resolve runtime requirements on the task config before finalization.

        Task registration and config construction must be usable without Kit.
        A task may declare ``requires_kit=True`` for additional Kit dependencies,
        including a finalizer that uses Kit APIs. Kit startup re-execs before
        native USD imports; no simulation context is created here.

        Returns:
            Launcher arguments incorporating the task's runtime requirements.
        """
        from isaaclab.app import validate_launch

        launcher_args = vars(args).copy()
        if launcher_args.get("physics"):
            raise ValueError(
                "--physics is not supported here; use physics=<preset> so physics "
                "is resolved before task finalization."
            )
        # Native IsaacLab configs need not declare this optional task contract.
        requires_kit = getattr(cfg, "requires_kit", False)
        if not isinstance(requires_kit, bool):
            raise TypeError("env config requires_kit must be a boolean")
        if requires_kit:
            launcher_args["require_kit"] = True
        # Graph-node cameras are created after scanning, so honor Dextrah's
        # renderer metadata when present. Native configs expose cameras directly.
        if hasattr(cfg, "renderer_cfg") and cfg.renderer_cfg.renderer_type == "isaac_rtx":
            launcher_args["require_kit"] = True
        _, kit_sources = validate_launch(cfg, launcher_args)
        needs_kit = bool(kit_sources)
        if self._prepared_needs_kit is False and needs_kit:
            task = getattr(args, "task", type(cfg).__name__)
            raise ValueError(
                f"Task {task} introduced a Kit requirement during finalization; "
                "declare requires_kit=True on its env config before finalization."
            )
        if needs_kit and self._app is None:
            if launcher_args.get("device") is None:
                launcher_args["device"] = cfg.sim.device
            environment = dict(os.environ)
            environment[_BOOTSTRAP_ENV] = json.dumps(launcher_args, default=os.fspath)
            print(
                "[INFO] Resolved task config requires Kit; restarting before USD imports.",
                flush=True,
            )
            os.execvpe(sys.executable, [sys.executable, *self._original_argv[1:]], environment)
            raise RuntimeError("Kit bootstrap exec unexpectedly returned")
        if self._bootstrapped_kit and not needs_kit:
            raise RuntimeError(
                "Resolved runtime changed across Kit bootstrap; refusing a mismatched launch"
            )
        self._prepared_needs_kit = needs_kit
        return launcher_args

    def launch(self, cfg, args):
        from isaaclab.app import launch_simulation

        launcher_args = self.prepare(cfg, args)
        self.enter_context(launch_simulation(cfg, launcher_args))
