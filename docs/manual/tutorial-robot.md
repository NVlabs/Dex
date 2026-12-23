# Add a robot

[Add a task](tutorial-task.md) picked a shipped robot by its cell; this page
adds a cell of your own.

A robot enters Dex once, as a **cell**, and every task builder finds it there
by its profile name. Three cells ship in the robots index,
[`ROBOT_CELLS`](../../src/dextrah/robots/__init__.py): `kuka_allegro`,
`rizon4s_sharpa` and `droid_fr3`. This page lists what a cell holds and the
files a new robot needs.

## What a cell holds

A cell ([`RobotCellCfg`](../../src/dextrah/robots/cell.py)) holds the robot's
facts that tasks read instead of restating:

- `profile_cfg`: the robot profile, named after its fabrics-sim robot YAML;
- `robot_cfg`: the Isaac Lab articulation;
- `base`: `FixedBaseCfg` or `FloatingBaseCfg`;
- `hands`: one hand rig per arm of the profile (PCA basis, contacts, tactile);
- `cameras`: the rig's cameras, keyed by the physical camera;
- `world`: the table world, or `None` for a robot without one.

A part a robot lacks is `None` with its reason. A builder looks the cell up with
`robot_cell(profile_cfg.name)`, which refuses a name the index does not list and
names the ones it does, so each fact about a robot has one source.

## Fixed or floating base

`FixedBaseCfg` welds the root to the world at the profile's `robot_base_pos` and
`robot_base_rot`. `FloatingBaseCfg` makes the root a free body that spawns at
the same pose; nothing in the program environment drives or re-poses it. The
task families build the same graph on either kind
([`test_family_cells.py`](../../tests/program/test_family_cells.py)). The three
shipped cells are fixed-base.

The families drive the profile's one active arm and its hand. A cspace action
chain refuses a robot whose joints are not exactly that arm and hand, while the
pose-and-PCA action builds on the active arm of any profile.

## Checklist

1. `src/dextrah/robots/<robot>/{__init__,constants,profile,cell}.py`, plus
   calibration modules if it has cameras; one `HandRigCfg` per arm of the profile.
2. `src/dextrah/assets/<robot>/<robot>.py` with its `ArticulationCfg`, imported
   via `dextrah.compat.isaaclab_cfg`.
3. fabrics-sim: the URDF at `<urdf_dir>/<urdf_model>` for geometry and collision
   spheres, a robot YAML named `profile.name`, and the world YAML the cell's
   `TableWorldCfg` names (`<name>_boxes` today). The Kuka-Allegro and
   Rizon-Sharpa profiles also declare `<usd_dir>/<usd_model>`: their limits and
   FK use that fabric USD, preserving the public joint order.
4. One row in `ROBOT_CELLS` (`src/dextrah/robots/__init__.py`), keyed by
   `profile.name`. No task family registers robots.
5. Deployment: a row in `_ROBOT_TYPE_BY_PROFILE`
   (`src/dextrah/deployment/sim_shm.py`) under the same name; without it deploy
   raises. The machine YAML's `cell:` is that name too.
6. `tests/program/test_cells.py` checks every indexed cell (every field set,
   imports without Kit); pin the new cell's sources there.

A task takes its profile and articulation from the new cell as
[Add a task](tutorial-task.md#1-pick-the-robot-by-its-cell) shows.

Next: [Add a sensor](tutorial-sensor.md) adds a source node a student's layout
can name.
