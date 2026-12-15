# AGENTS.md — env-program stack

Guidance for the program env: its three packages `src/dextrah/program/` (the framework),
`src/dextrah/nodes/` (the cold node library) and `src/dextrah/tasks/` (the hot task layer). The
repo's root `AGENTS.md` (its "Design rules" and "Env-program stack" sections) applies here too.

The design record `DESIGN.md` sits beside this file: before editing a file, read the entries
whose `binds:` name it; declare any departure under *Departures from the design record* in the
MR description.

`physics=physx` (default) or `physics=newton_mjwarp` selects a program task's physics backend.
Per-env object spawning (the default on KA/RS reposing) authors one scaled
prototype per world on Newton; TacMap tactile tasks refuse Newton.
`env.physics_reset_dwell` states the reset-randomization dwell independently of the backend.
The family cfgs state 0; a run that needs a nonzero dwell overrides it explicitly, and
`pytest tests/program -m gpu -k newton_smoke` steps each family under it.
