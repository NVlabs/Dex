"""Program: a finalized graph bound to named entry points.

The single artifact a builder returns (``g.program(**entries)``). Entry
points are plain callables (closures over handles) or None (a declared
no-op). The Program carries the audits:

- ``assert_cycle_complete()`` — every ProgressiveStatefulNode stepped
  exactly its expected count since the last cycle boundary (default 1;
  the Tick is typically set to physics-steps-per-cycle). Freeze (0) and
  double-advance are the same assert.
- ``check_idempotent_refreshes()`` — refresh every idempotent node twice,
  assert state unchanged: a node misfiled as idempotent fails at build
  time, not in a training curve.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import torch

from ._core import AuditError, GraphError, TensorRef

if TYPE_CHECKING:
    from ._graph import Graph


def _noop(*args: Any, **kwargs: Any) -> None:
    return None


@contextlib.contextmanager
def _rng_guard() -> Iterator[None]:
    """Keep dry-cycle sampling out of the run's random stream."""
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


class Program:
    def __init__(
        self,
        graph: Graph,
        entries: dict[str, Callable[..., Any] | None],
        expected_steps: dict[Any, int] | None = None,
        deployment: Any = None,
        regions: dict[str, set[str]] | None = None,
    ) -> None:
        self._g = graph
        self._entry_names = list(entries)
        # the raw (unbound) hook: observation_refs() replays it under ref
        # mode, outside any entry-attribution scope
        self._get_observations = entries.get("get_observations")
        self.warmup_returns = {}
        # The deployment plan and its validated regions ride the
        # Program downstream (plan export, sidecar). Plain
        # attributes — a task may also assign them after construction.
        self.deployment_plan = deployment
        self.deployment_regions = regions
        # How many steps each entry contributed to each progressive node
        # in a FULL dry cycle (None until one has run): the static scope a
        # restricted ``setup(entries=...)`` audits against.
        self._entry_owners: dict[str, dict[str, int]] | None = None
        self._detached = False
        deploy = graph._deploy
        self._expected = {
            state: 1
            for state in graph._nodes
            if state.kind == "progressive" and (deploy is None or state.name in deploy.members)
        }
        for name, fn in entries.items():
            # hasattr(self, ...) covers methods AND the instance attrs
            # set above (deployment_plan, warmup_returns, _expected, ...)
            # — an entry named after either would silently clobber it, so
            # every instance attribute must be assigned BEFORE this loop
            if hasattr(self, name):
                raise GraphError(f"entry name {name!r} collides with a Program attribute")
            setattr(self, name, self._bind(name, fn))
        if expected_steps:
            for node, count in expected_steps.items():
                state = graph._by_node.get(node)
                if deploy is not None and (
                    state is None or state.kind == "inert" or state.name not in deploy.members
                ):
                    continue  # non-member in a deploy build: never stepped
                if state is None or state.kind != "progressive":
                    raise GraphError(
                        f"expected_steps: {node!r} is not a progressive node of this graph"
                    )
                self._expected[state] = count
        graph.register_program(self)

    def _bind(self, name: str, fn: Callable[..., Any] | None) -> Callable[..., Any]:
        if fn is None:
            return _noop
        graph = self._g

        def entry(*args: Any, **kwargs: Any) -> Any:
            self._check_not_released(f"entry {name}()")
            # Attribution scope: reads resolved while inside are recorded
            # against this entry's name (graph.entry_reads()), which is what
            # replaces the API sink nodes for the deployment plan and
            # the dead-output scan.
            prev = graph._entry
            graph._entry = name
            try:
                return fn(*args, **kwargs)
            finally:
                graph._entry = prev

        entry.__name__ = name
        return entry

    def buffer(self, key):
        """Raw buffer read by name-form key ("node.attr", or an external).

        The graph's non-resolving read: the value exactly as the last wave
        left it, never triggering computation. The right read for
        monitoring, success accounting, and visualization OUTSIDE the entry
        hooks — a resolving handle read there could re-run members a reset
        left flagged stale.
        """
        self._check_not_released(f"buffer({key!r})")
        return self._g.buffer(key)

    @property
    def entry_names(self) -> list[str]:
        return list(self._entry_names)

    @property
    def graph(self) -> Graph:
        """The underlying finalized graph (introspection, name-form
        bridging: ``ref()``, ``ref_key()``, ``buffer()``, wiring dumps)."""
        return self._g

    def observation_refs(self) -> dict[str, TensorRef | dict[str, TensorRef]]:
        """The role-keyed observation structure, as build-time refs.

        Invokes the ``get_observations`` entry once under scoped
        build-mode reads — attribute reads return ``TensorRef``s, stages
        cannot run, and nothing lands in entry attribution — and returns
        the role-keyed structure exactly as the hook emits it: each role
        maps to a channel dict (insertion order IS the network input
        layout) or a bare packed ref. The deploy side's source of truth
        for the policy network's input key order. Works on deploy builds
        too — channels of non-member nodes come back as refs on inert
        stand-ins.

        Raises:
            GraphError: no ``get_observations`` entry, the hook is not
                pure attribute reads, or its return is not role-keyed.
        """
        if self._get_observations is None:
            raise GraphError("observation_refs() requires a get_observations entry")
        return self._g._observation_refs(self._get_observations)

    def auxiliary_refs(self) -> dict[str, TensorRef]:
        """Capture auxiliary output refs without evaluating any observation nodes.

        Hosts can resolve future labels independently of student features. An
        observation-only entry has no auxiliary outputs.
        """
        if self._get_observations is None:
            raise GraphError("auxiliary_refs() requires a get_observations entry")
        _, auxiliary = self._g._observation_result_refs(self._get_observations)
        return auxiliary

    # ── driver surface ───────────────────────────────────────────────────

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._check_not_released("reset()")
        self._g.reset(env_ids)

    def assert_cycle_complete(self) -> None:
        """Call at each cycle boundary (top of pre_physics_step). Checks and
        zeroes the per-node step counters."""
        self._check_not_released("assert_cycle_complete()")
        problems = []
        for state, expected in self._expected.items():
            if state.step_count != expected:
                problems.append(
                    f"{state.name}: {state.step_count} step(s) this cycle (expected {expected})"
                )
            state.step_count = 0
        if problems:
            raise AuditError(
                "cycle incomplete — "
                + "; ".join(problems)
                + ". A count of 0 is a freeze (a hook forgot the step / the "
                "tick); more than expected is a double-advance."
            )

    def check_idempotent_refreshes(self) -> None:
        """Refresh each idempotent node twice; the second call must not
        change its state. Run once from the dry cycle."""
        self._check_not_released("check_idempotent_refreshes()")
        for state in self._g._nodes:
            if state.kind != "idempotent" or not state.has_refresh:
                continue
            state.node.refresh()
            snapshot = {
                attr: slot.buffer.clone()
                for attr, slot in state.slots.items()
                if slot.buffer is not None
            }
            state.node.refresh()
            for attr, before in snapshot.items():
                after = state.slots[attr].buffer
                if not torch.equal(before, after):
                    raise AuditError(
                        f"{state.name}.refresh() is not idempotent — "
                        f"{state.name}.{attr} changed on a second call. A "
                        f"state transition belongs on a "
                        f"ProgressiveStatefulNode.step()"
                    )

    def setup_scene(self, scene: Any, clone: Callable[[list[Any]], Any] | None = None) -> list[Any]:
        """DirectRLEnv._setup_scene delegation: pre-clone scene nodes, clone,
        post-clone scene nodes — the same split as the old driver. Scene
        nodes are discovered by duck-typing (a ``setup_scene`` method);
        ``post_clone_setup`` (class attribute, default False) picks the
        side of the clone.

        ``clone``: driver-supplied callable ``clone(pre_clone_nodes)`` that
        performs the environment replication (Isaac Lab 3's ClonePlan path);
        default falls back to ``scene.clone_environments`` (Isaac Lab 2).
        Returns the scene-node list so the driver can run version-specific
        post-steps (e.g. IL3 collision filtering)."""
        self._check_not_released("setup_scene()")
        nodes = [state.node for state in self._scene_states()]
        pre = [n for n in nodes if not getattr(n, "post_clone_setup", False)]
        for node in pre:
            node.setup_scene()
        if clone is not None:
            clone(pre)
        else:
            scene.clone_environments(copy_from_source=True)
        for node in nodes:
            if getattr(node, "post_clone_setup", False):
                node.setup_scene()
        return nodes

    def _scene_states(self) -> list[Any]:
        """The scene-node set, by ONE definition everywhere: a non-inert
        node with ``setup_scene()`` — the sim-handle owners that author
        and clone the stage. ``setup_scene()``, ``bind_scene()`` and the
        ``setup(seed="adopt")`` gate all walk this list and nothing else
        (the gate skips its stateless members: a stateless scene node
        authors and binds handles but owns no state, so its outputs stay
        ``compute()``'s and there is nothing for ``adopt()`` to seed).
        Inert deploy stand-ins are skipped explicitly: the absorbing
        sentinel makes ``hasattr()`` true for any name. A class that
        defines ``bind_scene()`` without ``setup_scene()`` cannot reach
        this set and is refused at registration
        (``Graph._check_kind_methods``) rather than silently never bound."""
        return [
            state
            for state in self._g._nodes
            if state.kind != "inert" and hasattr(state.node, "setup_scene")
        ]

    def bind_scene(self) -> list[Any]:
        """Bind a freshly built program to a LIVE, already-authored stage —
        the behavior-swap path. Scene nodes bind handles to scene entities
        that already exist (host-owned, in the ``InteractiveScene`` dicts);
        nothing is authored, cloned, or torn down here.

        Contract: nodes may cache HANDLES across a rebind but never
        TENSORS — any tensor captured at build time (CUDA graphs, cached
        view pointers) is invalid after a rebind, which is why re-capture
        is a first-class swap step. A scene node without ``bind_scene()``,
        or a bind against a missing entity, means the live stage cannot
        host this graph: reject loudly, never author on this path."""
        nodes = [state.node for state in self._scene_states()]
        unbindable = sorted(type(n).__name__ for n in nodes if not hasattr(n, "bind_scene"))
        if unbindable:
            raise GraphError(
                f"bind_scene: scene nodes {unbindable} do not implement "
                f"bind_scene() — this graph cannot swap onto a live stage; "
                f"stage rebuild (worker restart) required"
            )
        for node in nodes:
            node.bind_scene()
        return nodes

    def detach(self) -> None:
        """Release a program being swapped out: node hooks, then the one
        buffer teardown (``release_buffers()``), then the slot storage
        itself. A second call is a no-op; a call after a bare
        ``release_buffers()`` raises (the hooks could no longer read).

        First every non-inert node gets its ``detach()`` hook, in
        registration order, while the buffers are still alive: nodes
        owning resources beyond slots (warp streams, pinned views, captured
        CUDA graphs, cached view pointers) release them here, and a hook
        may read its own outputs on the way out (copy a last value, park a
        handle). Those resources alias slot storage, so they must be
        released BEFORE the storage goes back to the allocator — a capture
        retained over memory the allocator may hand to the incoming
        program is the failure this order prevents.

        Then ``release_buffers()`` drops every slot and external buffer and
        latches the graph released, so a stage, ``reset()`` or a second
        ``setup()`` on the detached program raises instead of quietly
        re-allocating storage behind a dead program. On top of that each
        slot storage is resized to zero bytes: slot buffers are graph-owned
        clones (the strict-copy write makes them), so a tensor a caller
        took earlier through ``prog.buffer(...)`` still points at that
        storage, and after the resize its next read raises instead of
        silently serving stale values — and the memory returns now, not
        when the last stale reference dies. ``release_buffers()`` alone
        keeps a caller's tensor valid; a swapped-out program's tensors are
        stale by definition, which is why ``detach()`` goes further. Pinned
        tensors are the pinner's, not the graph's, and are left alone. The
        swap-soak test's VRAM-returns-to-steady assert enforces that nodes
        release in the hook. The live stage and the host-owned scene
        handles are untouched — they belong to the env, not the graph. A
        second ``detach()`` is a no-op; ``detach()`` after a bare
        ``release_buffers()`` raises (the hooks could no longer read)."""
        if self._detached:
            return
        if self._g.released:
            # release_buffers() already dropped the buffers the hooks read on the way out;
            # a program being swapped out is detached, not released, so this is a caller
            # mix-up and the resources the hooks would release are at stake
            raise GraphError(
                f"graph {self._g.name!r}: detach() after release_buffers() — the detach hooks "
                f"have nothing left to read; call detach() instead of release_buffers() on a "
                f"program being swapped out"
            )
        for state in self._g._nodes:
            if state.kind == "inert":
                continue
            hook = getattr(state.node, "detach", None)
            if callable(hook):
                hook()
        # slot buffers AND the engine-allocated external buffers: both are graph-owned, so a
        # tensor a caller took through prog.buffer() of either kind goes stale the same way
        storages = [
            slot.buffer.untyped_storage()
            for state in self._g._nodes
            for slot in state.slots.values()
            if slot.buffer is not None
        ]
        storages += [
            ext._buffer.untyped_storage()
            for ext in self._g._externals.values()
            if ext._buffer is not None
        ]
        self._g._release_buffers()
        for storage in storages:
            storage.resize_(0)
        self._detached = True

    def setup(
        self,
        warmup_args: dict[str, tuple[Any, ...]] | None = None,
        warmup_repeats: dict[str, int] | None = None,
        entries: Sequence[str] | None = None,
        seed: str = "reset",
        allow_frozen: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """ONE DRY CYCLE at build time: seed, run every entry once (with
        the caller-supplied args, e.g. a zero action for pre_physics_step;
        ``warmup_repeats`` matches an entry's real cadence, e.g.
        apply_action = physics steps per cycle), then validate and re-seed.

        The dry cycle runs the REAL entry hooks. In a training program
        those hooks write the sim — joint targets on the articulation, a
        wrench on the object — exactly as a live step would, so after
        ``setup()`` the world carries one cycle of writes from THIS
        program's hooks under the warmup args. ``seed`` chooses only how
        node state is seeded around that cycle; it does not and cannot
        make the entries side-effect free.

        ``entries``: restrict the dry cycle to these entry names — a deploy
        build runs only the entries whose region-slice is non-empty (the
        others read non-member state that has no pin). With a strict
        subset the exactly-once audit keeps checking every progressive
        node against its expected count — a count of 0 is a freeze, an
        undercount is one unless it equals exactly the steps the omitted
        entries contributed in the recorded full cycle (the run entries
        must still deliver their recorded share) — and
        exempts only the nodes it can tell belong to an OMITTED entry. That
        ownership is static, not observed: it comes from the entry-step
        attribution a previous FULL dry cycle on this program recorded, or
        from ``allow_frozen`` (progressive node names the caller declares
        the subset may leave at zero — the deploy member/region knowledge
        the caller has and the engine does not). A zero-count node whose
        ownership is unknown FAILS the audit like any other freeze: a
        deploy build never runs a full cycle, so there the exemption is
        always the caller's explicit act, never a default. ``allow_frozen``
        may carry the caller's whole static list — names of a deploy
        build's non-members are accepted and ignored (nothing steps them
        here); any other name outside the audited set is rejected.
        ``entries=()`` runs NO dry cycle: one seeding pass, no entry hooks,
        no idempotence check and no cycle audit — the exactly-once audit is
        then not exercised on this program. The external-input wiring
        check (every live-read external has a buffer or a pin) is NOT part
        of the dry cycle and still runs: its job is to fail before the
        run, and the live swap is the path where a mid-cycle failure costs
        the most. The step counters end at zero, as after every other
        ``setup()`` path.

        ``warmup_returns`` is per call: it is cleared at the start of each
        ``setup()`` and holds exactly the returns of the entries THIS call
        ran — empty after ``entries=()``, the subset after a restricted
        call. The returned dict is a copy of it.

        ``seed`` selects how node state is seeded around the dry cycle:

        - ``"reset"`` (default, the boot path): ``graph.reset()`` — nodes
          initialize by their training reset, which for scene sources means
          randomizing and WRITING spawn state into the sim.
        - ``"adopt"`` (the live-swap path): each resettable node's
          ``adopt()`` hook if it defines one, else its ``reset(None)``.
          The adopt contract: seed owned buffers by READING current
          sim/world state, never writing it. The SEEDING passes therefore
          leave the world alone; the dry cycle between them does not (see
          above). Preserving the world across a live swap is the HOST's
          job: snapshot what the program's entries write before
          ``setup(seed="adopt")`` and restore it after (dextrah's graph
          host does this for joint targets and the object wrench), or pass
          ``entries=()`` / a non-writing subset and forgo the audit.
          Enforced for the stateful scene nodes (the ``setup_scene`` set —
          the sim-handle owners — minus stateless ones, which own nothing
          to seed): missing ``adopt()`` there rejects the setup loudly, because one node respawning its slice of the world
          mid-swap while the rest continues is worse than either clean
          behavior. The gate is a heuristic, not a guarantee: a node can
          write sim state from ``reset()`` without owning scene handles (a
          gravity push, a material mutation). CONVENTION, engine-
          unenforceable: any node whose ``reset()`` writes sim/world state
          MUST implement ``adopt()``.

        Yields, in one pass: every tensor allocated (shapes available from
        ``warmup_returns``), every read attributed per entry
        (``graph.entry_reads()`` — the deployment plan's input), the
        exactly-once audit exercised on the REAL hook code, and the
        idempotence check. The RNG guard keeps the dry cycle's sampling out
        of the training run's stream; the final seeding pass re-seeds node
        state as if the dry cycle never happened (adopt reads the world as
        the dry cycle left it).
        """
        self._check_not_released("setup()")
        graph = self._g
        if graph._phase != "live":
            raise GraphError("setup() runs after the build block finalizes")
        if seed not in ("reset", "adopt"):
            raise GraphError(f"setup(seed={seed!r}): 'reset' or 'adopt'")
        if seed == "adopt":
            # only the kinds the adopt pass seeds (_seed) are gated: a
            # stateless scene node owns no state, so it has nothing to
            # adopt and the kind check forbids it an adopt() anyway
            missing = sorted(
                state.name
                for state in self._scene_states()
                if state.kind in ("idempotent", "progressive")
                and not callable(getattr(state.node, "adopt", None))
            )
            if missing:
                raise GraphError(
                    f"setup(seed='adopt'): scene nodes {missing} do not "
                    f"implement adopt() — cannot seed from the live world "
                    f"without respawning it; implement adopt() or swap "
                    f"with seed='reset'"
                )
        warmup_args = warmup_args or {}
        warmup_repeats = warmup_repeats or {}
        if entries is None:
            entry_names = list(self._entry_names)
            restricted = False
        else:
            unknown = [n for n in entries if n not in self._entry_names]
            if unknown:
                raise GraphError(f"setup(entries=...): unknown {unknown}")
            entry_names = list(entries)
            # the two spellings of "run everything" agree: an explicit full list
            # is the full cycle (ownership recorded), only a strict subset is restricted
            restricted = set(entry_names) != set(self._entry_names)
        audited = {state.name for state in self._expected}
        # a deploy build's non-members are never audited here (the same
        # rule expected_steps= applies), so the caller's static list may
        # name them freely
        non_members = (
            set()
            if graph._deploy is None
            else {state.name for state in graph._nodes if state.name not in graph._deploy.members}
        )
        unknown_frozen = sorted(
            n for n in (allow_frozen or ()) if n not in audited and n not in non_members
        )
        if unknown_frozen:
            # validated BEFORE the dry cycle runs: a rejected call must not
            # leave stepped counters behind for the next audit
            raise GraphError(
                f"setup(allow_frozen=...): not progressive audited nodes: {unknown_frozen}"
            )
        for name, ext in graph._externals.items():
            if graph._deploy is not None and not any(
                reader.kind != "inert" for reader in graph._readers.get(ext, ())
            ):
                continue  # only inert consumers: never read in this build
            if ext._buffer is None and ext._pin is None:
                raise GraphError(
                    f"external {name!r} has no value for the dry cycle — "
                    f"set() it before setup(), or declare it with a shape "
                    f"(external({name!r}, shape=...)) so it zero-allocates"
                )
        # Results are per call: a stale value from an earlier dry cycle
        # must not be reported for an entry this call did not run.
        self.warmup_returns = {}
        if restricted and not entry_names:
            # Explicit opt-out: seed once, run nothing, audit nothing. The
            # wiring check above has run; the counters end at zero as at
            # every cycle boundary.
            with _rng_guard():
                self._seed(seed)
            for state in self._expected:
                state.step_count = 0
            return {}
        # The graph's entry-step attribution keeps accumulating across every
        # cycle (live or dry) for the deployment plan; the ownership map wants
        # THIS cycle's counts alone, so they are read as the difference.
        steps_before = {entry: dict(counts) for entry, counts in self._g._entry_steps.items()}
        with _rng_guard():
            self._seed(seed)
            for name in entry_names:
                entry = getattr(self, name)
                args = warmup_args.get(name, ())
                for _ in range(warmup_repeats.get(name, 1)):
                    self.warmup_returns[name] = entry(*args)
            self.check_idempotent_refreshes()
            if restricted:
                self._assert_partial_cycle(entry_names, allow_frozen)
            else:
                self.assert_cycle_complete()
                self._record_entry_owners(steps_before)
            self._seed(seed)
        return dict(self.warmup_returns)

    def _record_entry_owners(self, steps_before: dict[str, dict[str, int]]) -> None:
        """After a complete dry cycle: invert the steps the graph attributed
        since ``steps_before`` (its entry-step map as the cycle began) into
        ``{progressive node: {entry: steps it contributed}}``. A full cycle
        steps every audited node exactly its expected count, so every node
        in ``_expected`` gets at least one owner here, and the per-entry
        counts sum to the expected count; the map is the static scope later
        restricted cycles audit against."""
        owners: dict[str, dict[str, int]] = {}
        for entry, counts in self._g._entry_steps.items():
            before = steps_before.get(entry, {})
            for name, count in counts.items():
                stepped = count - before.get(name, 0)
                if stepped:
                    owners.setdefault(name, {})[entry] = stepped
        self._entry_owners = owners

    def _assert_partial_cycle(
        self, entry_names: Sequence[str], allow_frozen: Sequence[str] | None
    ) -> None:
        """The cycle audit for a dry cycle restricted to ``entry_names``.
        Every progressive node is held to its expected count unless it is
        known to belong only to an omitted entry: ``allow_frozen`` names
        (declared by the caller) or, when a full dry cycle has run on this
        program, nodes whose recorded owners are all outside
        ``entry_names``. The scope is never derived from the audited run
        itself — a node stepped by a run entry and left at 0 is a freeze
        and is reported. Without ownership information a zero-count node
        cannot be told from one an omitted entry owns, and an unproven
        freeze is reported as a freeze: the exemption must come from the
        caller (``allow_frozen``), never from the engine giving up. Every
        counter is zeroed, as at a cycle boundary."""
        run = set(entry_names)
        declared = set(allow_frozen or ())
        owners = self._entry_owners
        problems = []
        for state, expected in self._expected.items():
            count, name = state.step_count, state.name
            state.step_count = 0
            if count == expected:
                continue
            if count > expected:
                # double-advance (or a hook that stepped and skipped the
                # tick): wrong regardless of who owns the node
                problems.append(f"{name}: {count} step(s) this cycle (expected {expected})")
                continue
            if count != 0:
                # an undercount is expected only when it equals what the omitted entries
                # contributed in the full cycle: the run entries must still deliver their
                # recorded share (a forgotten step or a wrong warmup_repeats is caught)
                if owners is not None:
                    its = owners[name]
                    owed = sum(c for e, c in its.items() if e in run)
                    if count == owed and owed > 0:
                        continue
                    problems.append(
                        f"{name}: {count} step(s) this cycle (expected {expected}; "
                        f"the run entries {sorted(e for e in its if e in run)} "
                        f"stepped it {owed} time(s) in the full cycle)"
                    )
                    continue
                problems.append(f"{name}: {count} step(s) this cycle (expected {expected})")
                continue
            if name in declared:
                continue  # the caller vouched for it
            if owners is not None:
                # every audited node has an owner once a full cycle ran
                # (_record_entry_owners): a missing key is an engine bug
                its = owners[name]
                mine = sorted(e for e in its if e in run)
                if not mine:
                    continue  # owned only by omitted entries
                problems.append(
                    f"{name}: 0 step(s) this cycle "
                    f"(expected {expected}; stepped by "
                    f"{mine} in the full cycle)"
                )
                continue
            problems.append(
                f"{name}: 0 step(s) this cycle (expected "
                f"{expected}; ownership unknown — no full dry "
                f"cycle has run on this program, so if an "
                f"omitted entry owns it declare it with "
                f"allow_frozen=)"
            )
        if problems:
            raise AuditError(
                "restricted dry cycle incomplete — "
                + "; ".join(problems)
                + ". A count of 0 is a freeze (a hook forgot the step / the "
                "tick); more than expected is a double-advance."
            )

    def _seed(self, mode: str) -> None:
        """One seeding pass over the resettable nodes — the same set, in
        the same REGISTRATION order, as ``graph.reset()`` walks. A
        ``Feedback`` consumer registered before its producer therefore
        seeds against the producer's previous buffer and sees the new one
        at its next refresh, exactly as after ``reset()``; the two paths
        agree by construction. ``"reset"`` delegates to it verbatim;
        ``"adopt"`` prefers each node's ``adopt()`` hook (read the live
        world into owned buffers) and falls back to ``reset(None)`` for
        nodes without one — correct for pure-compute nodes, whose reset
        touches nothing outside their own tensors."""
        if mode == "reset":
            self._g.reset()
        elif mode == "adopt":
            for state in self._g._nodes:
                if state.kind not in ("idempotent", "progressive"):
                    continue
                hook = getattr(state.node, "adopt", None)
                if callable(hook):
                    hook()
                else:
                    state.node.reset(None)
        else:
            raise GraphError(f"_seed: unknown mode {mode!r}")

    # ── node state carry (behavior swap) ─────────────────────────────────

    def state_dict(self) -> dict[str, Any]:
        """Collect carryable node state: ``{node_name: blob}`` from every
        non-inert node implementing ``get_state()``. Blobs are opaque to
        the engine — a node returns whatever ``set_state`` on a fresh
        instance of itself needs to continue (a counter, a baseline dict);
        ``None`` means "nothing to carry right now" and is skipped. One
        thing the engine does look at: any tensor inside a blob that
        shares storage with a graph slot buffer or an external input's
        buffer is cloned, because the swap flow calls ``detach()`` on this
        program (zeroing every such storage) before the incoming program loads the state — a
        reference would carry destroyed data. The same applies to any
        tensor a caller keeps from ``get_state()`` outside this method: a
        blob that aliases a slot buffer instead of cloning dies at the
        next ``detach()``."""
        slot_storages = {
            slot.buffer.untyped_storage().data_ptr()
            for state in self._g._nodes
            for slot in state.slots.values()
            if slot.buffer is not None
        }
        # the external-input buffers too: detach() resizes the same set it resizes here
        slot_storages |= {
            ext._buffer.untyped_storage().data_ptr()
            for ext in self._g._externals.values()
            if ext._buffer is not None
        }

        def snapshot(blob: Any) -> Any:
            # A blob that references a graph slot buffer (an owned output
            # returned as-is, or a container holding one) would be
            # destroyed by detach(), which resizes that storage to zero
            # before the incoming program loads the state: copy those
            # tensors out now. Independent tensors pass through untouched.
            if isinstance(blob, torch.Tensor):
                if blob.untyped_storage().data_ptr() in slot_storages:
                    return blob.detach().clone()
                return blob
            if isinstance(blob, dict):
                return {k: snapshot(v) for k, v in blob.items()}
            if isinstance(blob, (list, tuple)):
                items = [snapshot(v) for v in blob]
                if isinstance(blob, tuple) and hasattr(blob, "_make"):
                    # a namedtuple takes its fields positionally, not as
                    # one iterable; _make is its iterable constructor
                    return blob._make(items)
                return type(blob)(items)
            return blob

        out: dict[str, Any] = {}
        for state in self._g._nodes:
            if state.kind == "inert":
                continue
            hook = getattr(state.node, "get_state", None)
            if callable(hook):
                blob = hook()
                if blob is not None:
                    out[state.name] = snapshot(blob)
        return out

    def load_state_dict(self, blobs: dict[str, Any]) -> dict[str, list[str]]:
        """Apply carried state onto this program's nodes, in graph
        REGISTRATION order — the order ``graph.reset()`` and the seeding
        passes use, so a derived node registered after its upstream sees
        the upstream's restored state. The one shape this does not cover
        is a ``Feedback`` consumer registered BEFORE its producer: its
        ``set_state`` runs against the producer's pre-restore buffer and
        picks the restored value up at its next refresh, the same lag it
        has after ``reset()``. A name with no matching node, or a node without
        ``set_state``, is SKIPPED and reported, never an error — a swap
        that renames or replaces a node deliberately starts that node
        fresh. A ``set_state`` that raises propagates: the caller owns
        the failure path (the swap's rollback).

        Returns ``{"applied": [...], "skipped": [...]}``."""
        applied: list[str] = []
        for state in self._g._nodes:
            if state.kind == "inert" or state.name not in blobs:
                continue
            hook = getattr(state.node, "set_state", None)
            if callable(hook):
                hook(blobs[state.name])
                applied.append(state.name)
        return {"applied": applied, "skipped": sorted(set(blobs) - set(applied))}

    def sync_multi_gpu(self) -> None:
        """NCCL collectives, all ranks, before anything else in the cycle —
        discovery by duck-typing, absorbed from the old driver."""
        self._check_not_released("sync_multi_gpu()")
        for state in self._g._nodes:
            if state.kind == "inert":
                continue  # sentinel getattr would fake the hook
            hook = getattr(state.node, "sync_multi_gpu", None)
            if hook is not None:
                hook()

    # ── release ──────────────────────────────────────────────────────────

    @property
    def released(self) -> bool:
        """True once ``release_buffers()`` has run (the graph's flag)."""
        return self._g.released

    def release_buffers(self) -> None:
        """Drop every buffer the engine allocated. The program stays
        inspectable but can no longer compute; a second call is a no-op.

        Freed: every node output / owned-state slot buffer (pre-allocated
        at declaration or allocated by the first write), every external
        input's engine-owned buffer (the declared shape or the ``set()``
        clone) and every sharing Program's ``warmup_returns``. Left alone: pinned
        tensors (``pin()`` is zero-copy — the object is the caller's) and
        node instance attributes (the author's, not the engine's). Only
        references are dropped, never storage: a tensor a caller still
        holds stays valid.

        Afterwards every Program driver call raises ``GraphError`` — the
        entries, ``reset()``, ``setup_scene()``, ``setup()``, ``buffer()`` (every key),
        ``check_idempotent_refreshes()``, ``assert_cycle_complete()`` and
        ``sync_multi_gpu()`` — and so does every path that would re-allocate
        through ``graph`` or a handle the caller kept: a node stage, a
        resolving read, ``graph.reset()``, ``graph.buffer()``, an external's
        ``set()``/``write_()``/``read()``. A pinned ref is the caller's
        tensor, so ``graph.buffer()`` and an external's ``read()`` still hand
        it back. ``graph``, ``entry_names`` and ``observation_refs()`` still
        work.

        Associated CUDA captures are retired first, after synchronizing all
        submitted work on their devices (including work from dropped captures).
        A retained ``CapturedTick.replay()`` then raises ``GraphError``. Capture,
        replay and release are not thread-safe: the caller must serialize them
        with other graph operations across all threads using the same lock.
        The release-during-capture guard checks only the current context
        (normally thread-local). A capture running in another thread may be
        invisible to that guard, so it cannot replace the caller's lock.
        For captures using tensors fetched beforehand, pass their graphs to
        ``capture_tick(owners=)``.
        """
        self._g._release_buffers()

    def _check_not_released(self, op: str) -> None:
        self._g.track_capture()
        if self._g.released:
            raise GraphError(
                f"program {self._g.name!r} is released — release_buffers() "
                f"or detach() dropped its buffers, so {op} cannot run; introspection "
                f"(graph, entry_names, observation_refs) still works, build "
                f"a new program to compute again"
            )
