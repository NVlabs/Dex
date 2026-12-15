"""Pitfall-lint exemptions over the program package — hand-written, two sets.

Each entry is a violation of ``tests/program/test_pitfall_lints.py`` found on the
tree and kept knowingly, keyed ``path:symbol``, its owner named. Both sets are
pinned by ``test_allowlist_is_exactly_the_recorded_set`` (growth takes two visible
edits), an entry whose site is gone fails ``test_allowlist_entries_are_all_used``,
and a violation outside both fails ``test_tree_has_no_new_violation``. A new entry
is a reviewed decision, never a way to make the tree pass.

``ALLOWLIST`` is debt: each reason names the ``fix:`` that removes the sync and
the ``owner:`` of the file. The set only shrinks — the entry leaves the day the
fix lands.

``HOST_BY_NATURE`` is design: a stage-path site that is a host decision or a host
write (a Python branch on a reduced success rate, a USD pose or material write),
each reason naming ``why:`` and ``owner:``. It is not claimed to shrink; an entry
still leaves with its site.
"""

SCENE = "src/dextrah/nodes/scene"
FABRIC = "src/dextrah/nodes/fabric.py"
TASK = "src/dextrah/tasks"

USD_WRITE = "why: a USD write takes host arrays; owner: nodes/scene"
NEWTON_FIRST_RESET = (
    "why: the Newton render model exists only after sim.reset() and Program has no "
    "post-sim.reset(), pre-first-reset hook, so this one-time read happens on the first "
    "reset pass, as CameraSourceNode._ensure_setup does; owner: nodes/scene"
)

ALLOWLIST: dict[str, dict[str, str]] = {
    "host_sync": {
        f"{FABRIC}:FabricNode.reset": (
            "the arm / hand speed caps handed to fabrics-sim's adapter, whose API takes Python "
            "floats, converted once per reset so step() never synchronizes; fix: in fabrics-sim, "
            "the adapter takes tensors; owner: fabrics-sim"
        ),
        f"{FABRIC}:_tensor_fingerprint": (
            "hashes the adapter's world tensors on the host to key the adapter cache, once per "
            "adapter build; fix: key the cache by the cfg and asset identities; owner: nodes/fabric.py"
        ),
        f"{SCENE}/adr_stepper.py:ADRStepperNode._follow_track": (
            "reads the followed track's fraction on the host each reset to pick an ADR level; fix: "
            "receive the level from the track's host-side counter; owner: nodes/scene/adr_stepper.py"
        ),
        f"{TASK}/nodes/episode.py:EpisodeStateNode.reset": (
            "branches on whether any reset env has a pending dispersal; fix: draw for every reset "
            "env and select with torch.where; owner: nodes/episode.py"
        ),
    },
    "os_environ": {
        f"{SCENE}/adr_stepper.py:ADRStepperNode.sync_multi_gpu": (
            "reads WORLD_SIZE to decide the all_reduce; fix: torch.distributed.is_initialized(); "
            "owner: nodes/scene/adr_stepper.py"
        ),
    },
}

HOST_BY_NATURE: dict[str, dict[str, str]] = {
    "host_sync": {
        f"{SCENE}/adr_stepper.py:ADRStepperNode._check_and_advance_adr": (
            "the ADR advancement gate; why: a Python branch on the end-of-episode success rate, "
            "once per reset pass, is a host decision by design; owner: nodes/scene/adr_stepper.py"
        ),
        f"{SCENE}/camera.py:CameraSourceNode._ensure_setup": (
            "the one-time USD pose write of the first reset bakes env origins into the initial "
            f"camera pose; {USD_WRITE}"
        ),
        f"{SCENE}/camera.py:CameraSourceNode.reset": f"USD camera-pose writes; {USD_WRITE}",
        f"{SCENE}/visual_randomization.py:VisualRandomizationNode.reset": (
            f"the per-prim USD material loop runs over host env ids and a host ADR increment; {USD_WRITE}"
        ),
        f"{SCENE}/visual_randomization.py:VisualRandomizationNode._newton_visible_shapes_by_env": (
            "the one-time grouping of the renderer's visible shapes by env reads the Newton "
            f"model's shape_world / shape_flags arrays; {NEWTON_FIRST_RESET}"
        ),
        f"{SCENE}/visual_randomization.py:VisualRandomizationNode._ensure_newton_adr_initialized": (
            "the one-time download of the Newton texture-id table into the host mirror the "
            f"reset passes edit and upload whole; {NEWTON_FIRST_RESET}"
        ),
    },
    "os_environ": {},
}
