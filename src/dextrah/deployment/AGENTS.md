# AGENTS.md — `deployment/`

The robot host, viewers and transports against the sim plant. This folder's rules refine the repo's root
`AGENTS.md`; `DEPLOYMENT.md` is the operator guide and `README.md` the module map.

## Rules

- **Kit-free.** Everything the robot host imports runs without Isaac Lab, Isaac Sim or Kit
  (`tests/test_kit_free_deploy_surface.py`); Isaac Lab config classes come through
  `dextrah.compat.isaaclab_cfg`.
- **No robot-control import.** The sim plant and the real robot meet the same shared-memory
  contract (robot-control's `shared_memory.hpp`, pinned by `tests/test_sim_shm.py`); the real
  robot is swapped in by configuration, never by importing robot-control.
- **Design record.** Its entries *One deploy config per plant* and *Robot-free deployment names*
  (`../program/DESIGN.md`) bind this folder too.

## How deployment runs

A task declares a plan or `NO_DEPLOY`. Training exports `deployment_plan.json`;
hosts validate schema, digest, port shapes and dtypes and rebuild the trained
configuration without Kit on the robot side. Machine YAMLs name a trained run,
cell, SHM region and feed ports; missing run artifacts fail.

The program robot host runs sensor, external `DexRLPolicyDriver` inference and
Fabric against the sim worker's SHM using direct joint targets. Camera feeds use the two-part header/RGB wire, bind cell camera
names to ports, drain to newest and validate shape and timestamps. A declared
stereo pair delivers atomically; independent cameras deliver separately.
TacMap stays uint8 through sensing and transport and is blurred and scaled on
the policy path. The program host reads the driver's stream through a `ZmqFeed`.

The robot process boots policy mode and seeds the fabric from measured joints.
For the process/node map, see `docs/file_guide_for_new_system.txt`.
