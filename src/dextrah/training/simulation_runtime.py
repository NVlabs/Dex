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
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg

_BOOTSTRAP_ENV = "DEXTRAH_RESOLVED_KIT_LAUNCH"


def _needs_kit(config_scan, args):
    """Public Scan headline plus the launcher's explicit Kit requirements."""
    visualizers = args.get("visualizer") or []
    if isinstance(visualizers, str):
        visualizers = visualizers.split(",")
    livestream = args.get("livestream", -1)
    if livestream is None or int(livestream) < 0:
        livestream = os.environ.get("LIVESTREAM", 0)
    return bool(
        config_scan.needs_kit
        or config_scan.visualizer_intent["has_kit_visualizer"]
        or "kit" in [str(value).strip().lower() for value in visualizers]
        or args.get("experience")
        or int(livestream) > 0
        or args.get("require_kit")
    )


def _start_kit(launcher_args):
    """Start Kit through AppLauncher, ending the process if it cannot start.

    A failed start can leave Kit half up, and its automatic shutdown at
    interpreter exit can hang on the device that failed: a rank whose GPU could
    not create a CUDA context never exited, and the other ranks of its job waited
    in NCCL setup for a day. Nothing of a half-started Kit is worth closing, so
    the error is reported and the process ends with status 1 at once, which
    torchrun sees and ends the job.
    """
    from isaaclab.app import AppLauncher

    # AppLauncher consumes/replaces sys.argv while starting Kit. The
    # application parser still needs the original arguments afterwards.
    application_argv = sys.argv.copy()
    try:
        return AppLauncher(launcher_args).app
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
            # AppLauncher's own status-aware atexit handles setup/import failures
            # before the caller's main handler. Registering close() here would
            # run first and mask those failures with its default success status.

    def _close_app(self, exit_code):
        app, self._app = self._app, None
        if app is not None:
            app.close(exit_code=exit_code)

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
        from isaaclab.app import launch_simulation, scan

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
        config_scan = scan(cfg, launcher_args)
        needs_kit = _needs_kit(config_scan, launcher_args)
        if self._prepared_needs_kit is False and needs_kit:
            task = getattr(args, "task", type(cfg).__name__)
            raise ValueError(
                f"Task {task} introduced a Kit requirement during finalization; "
                "declare requires_kit=True on its env config before finalization."
            )
        if needs_kit and self._app is None:
            if config_scan.has_ovrtx or config_scan.has_ovphysx_physics:
                # Let the public launcher explain invalid combinations before
                # any restart (OVRTX/OvPhysX cannot share a process with Kit).
                self.enter_context(launch_simulation(cfg, launcher_args))
                raise RuntimeError("Unexpectedly accepted an incompatible Kit runtime")
            launcher_args["enable_cameras"] = bool(
                launcher_args.get("enable_cameras")
                or config_scan.has_kit_camera
                or config_scan.visualizer_intent["has_kit_streaming_view"]
            )
            launcher_args["visualizer_intent"] = config_scan.visualizer_intent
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
