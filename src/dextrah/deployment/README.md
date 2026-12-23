# Deployment

Single-process deployment of a program run: the plan's robot processes
(sensor + policy + fabric) run as **one** `ProgramRobotHost` in **one** process
(`program/launch.py`). The only other process is the plant — the program sim
worker — behind one POSIX SHM region with robot-control's `shared_memory.hpp`
binary layout. The real-robot deploy path is not part of this tree.

## Architecture

```
Plant                         POSIX SHM              Robot process
  program sim worker          (q, qd, cpp_seq)       program/launch.py
  (program/sim_worker.py) ──────────────────────>      ProgramRobotHost:
                                                       sensor -> policy -> fabric
                         <──────────────────────      DexRLPolicyDriver (CUDA-graph
                              (joint targets,          capturable inference)
                               py_cmd_seq)                  ^
                                                            │ camera frames + TacMap
Cameras (one SHM region per plan camera, or external ──────┤
publishers on the two-part header + RGB ZMQ wire)          │
TacMap (the sim worker publishes on the camera wire) ──────┘
```

Despite the historical `ka` module names, the launcher reconstructs the robot
profile and task from the run's `deployment_plan.json` and supports both
Kuka-Allegro and Rizon-Sharpa. A run without the plan is refused. Rizon TacMap
policies add one explicit latest-frame ZMQ stream from the plant: the sim worker
publishes the unblurred maps on the camera wire (`DEPLOYMENT.md`, TacMap transport).

The plant is the clock: the robot process gates on `cpp_seq` advancing
`control_dt × cpp_seq_hz` counts (the sim plant bumps once per physics step, so
this is exactly `env_decimation`), does one mutex-consistent SHM read, computes obs → inference → the
tick's single fabric target wave (training's contract: the fabric integrates
exactly 1×/tick; the obs path reads fabric state as a snapshot), and writes
one joint-target command back.

## Running

Run from a copy of the robot's template under `configs/local/` with its `wandb.entity` and `wandb.run` set
(the top-level README's Deployment section):

```bash
# Sim: spawns the worker + the robot process from one yaml of machine facts
python -m dextrah.deployment.launch --config configs/local/deploy.yaml

# Episodic benchmark protocol (per-episode resets, lockstep pacing)
python -m dextrah.deployment.launch --config configs/local/deploy.yaml \
    --num_episodes 250 --seed 42 --lockstep step

# Resolve + print the plan without launching anything
python -m dextrah.deployment.launch --config configs/local/deploy.yaml --print-plan --seed 42
```

On every episodic reset, the robot process waits up to 5 seconds for a frame
newer than the reset from every configured camera and TacMap feed. Missing data
is fatal.

The deploy yaml holds machine facts (wandb run, plant kind, device, SHM name,
camera ports, a `tactile:` block exactly when the plan streams TacMap, an
optional `viser:` block and the `cell:` those blocks need); every other key is refused by name. Each shipped deploy yaml
leaves `wandb.run` unset and `wandb.entity` `???`: set them to the dex-rl run being deployed and its
W&B entity (the launcher refuses either unset); policy-specific deploy yamls are not needed. Checkpoint,
plan, control clock, ADR level and env args derive from the run's own
artifacts, cached under `wandb_downloads/`; anything missing is a hard error.
On a cache miss the launcher resolves from wandb directly (the image ships
wandb; needs a `WANDB_API_KEY`). A machine kept offline points `cache_root` at
a pre-populated cache. The clients: [DEPLOYMENT.md](DEPLOYMENT.md#program-clients).

The TacMap feed is one more camera-shaped stream: the camera wire's two-part
message with the `F × H × W` uint8 maps as payload, drained to the newest
stamp. The maps land in the raw byte external `sharpa_tactile_deform_raw`;
`tactile_preproc` in the policy subgraph rescales it to the unit-interval float
`sharpa_tactile_deform` the policy trained on, as `image_preproc` does for the
camera frames, so the wire and the Viser panels stay in bytes.

### Recorded cameras

The plan records each camera port's cell camera, size and calibration, and
declares stereo pairs and independent views. Program yamls bind cell camera
keys (`cameras: {left: 5580, right: 5581}`), or `{}` for the sim plant's SHM
regions. Every view retains its recorded raw size.

Start the camera publishers and controller before the launcher. Receive shapes
and pairing come from the plan; with `cell:` set, the launcher holds each
recorded camera against the cell before any spawn. See [Image transport](DEPLOYMENT.md#protocol-contracts).

## Browser visualization

An optional `viser:` block, for a stereo plan, starts a read-only browser
observer alongside the robot process:

```yaml
viser:
  host: 0.0.0.0
  port: 8080
  policy_port: 5590
  collision_port: 5593
  publish_hz: 10.0
```

None of these ports has authentication: the robot's policy and collision
streams bind the deploy yaml's `bind_address`, and `host: 0.0.0.0` serves the
browser on every interface. Keep the machine on an isolated network unless both
are `127.0.0.1`.

The robot process publishes synchronized measured joints, the stereo camera
panels, the mode-qualified auxiliary object prediction, and Fabric collision
state. The camera panels are each camera's latest staged frame (the previous
tick's) through its stream's own policy conversion, computed at publish, so
they stay live in every mode without running policy inference; the observer
hides the stale auxiliary prediction until policy mode resumes. All streams are latest-wins and
nonblocking, so a slow or disconnected browser cannot stall control. Run only the observer with
`python -m dextrah.deployment.launch --config <yaml> --process viser`.
The launcher validates that the HTTP port and both stream ports are distinct and in range.

## Boot mode

The robot process boots `policy`: the policy drives from the first tick, the
fabric seeded from measured joints, and a plan with no `policy` source is refused
([DEPLOYMENT.md](DEPLOYMENT.md#program-clients)).

## Files

| File | Role |
|------|------|
| `launch.py` | Deploy launcher: resolve run artifacts, spawn plant + robot |
| `program/launch.py` | The program half of the launcher and the robot process |
| `program/host.py`, `program/robot_loop.py` | `ProgramRobotHost` and its tick loop |
| `program/sim_worker.py` | Program sim plant (Isaac Lab physics + SHM) |
| `program/schema.py`, `program/scaffold.py`, `program/feeds.py`, `program/ports.py` | Plan schema checks, the Kit-free cfg rebuild, the TacMap, stream-region and foveated-image feeds, port specs |
| `play_robot.py` | Sensor budgets and the SHM attach the robot process uses |
| `policy_driver.py` | `DexRLPolicyDriver`: capture-ready policy inference (static buffers, mu-only) |
| `play_viser.py`, `viser_scene.py`, `viser_streams.py` | Browser observer and latest-wins debug streams |
| `artifacts.py` | Run artifact resolution (cache first, wandb on miss) |
| `sim_shm.py` | The robot and camera SHM layouts: `ShmClient` + `SimRobotSharedMemory` (+ sim-only episodic block), `CameraShmClient` + `SimCameraSharedMemory` |
| `cameras.py` | Plan camera records and YAML camera port bindings |
| `camera_feeds.py` | Shared camera feeds on the two-part header/RGB wire (ZMQ) or program sim SHM; a declared pair is one `PairedCameraFeed` |

### SHM names

| SHM | Source | Description |
|-----|--------|-------------|
| `program_ka_sim` / per-config names | program sim worker | Robot joint state + direct commands (name from the deploy yaml's `robot_shm`) |
| `<robot_shm>_<plan port>` | program sim worker | One camera region per plan camera port (`program/sim_worker.py` `region_name`), all regions of a render cycle under one stamp |

## Timeout / Fallback

If the robot process stops sending commands (`py_cmd_seq` unchanged past the
timeout), robot-control's C++ driver switches to fallback damping
(`qdd = -damping * qd`), decaying to rest; normal operation resumes when
commands return. The program sim worker has no fallback: under `--lockstep off`
it keeps running on its last target, under `step` a 5 s wait raises
`TimeoutError`.

## Tests

```bash
# Unit tests (CPU, no Isaac Lab)
python -m pytest tests/test_sim_shm.py tests/program/test_program_launch.py \
    tests/program/test_program_feeds.py tests/program/test_program_robot_loop.py \
    tests/program/test_program_deploy_schema.py tests/program/test_program_clients.py -v
```
