# Deployment Notes

## Architecture (single-process)

Two processes communicate via POSIX shared memory:

1. **sim worker** — `program/sim_worker.py`, the program sim plant: steps the
   run's env, writes joint state and camera regions to SHM and reads direct
   joint-target commands (`py_cmd_position` / `py_cmd_seq`).

2. **robot process** — `program/launch.py`: the plan's robot processes rebuilt
   as one `ProgramRobotHost` union in one process, launched with the sim worker
   via `python -m dextrah.deployment.launch --config <yaml>`. It boots the
   policy, which drives from the first tick.

The real-robot deploy path (robot-control's C++ driver as the plant, the Jetson
images) is not part of this tree; the SHM layout it shares with robot-control's
`shared_memory.hpp` is unchanged ("Protocol contracts").

### Checkpoint asset trees

Each program process checks the checkpoint's complete `asset_pins` set against the task
and recorded agent declarations before constructing the task or robot profile.
Replay and the simulator bind the task's trees; robot processes and Viser
bind only task trees marked `robot=True`. Agent-only trees and input lineage are
never fetched by these consumers. A missing declared pin requires retraining or
replaying on the training commit; current files never backfill an old checkpoint.

The parent selects trees for the processes being launched: `--process robot`
or `viser` binds only robot-marked trees. A launch including the simulator
binds all task trees.

Consumers read declarations from their Kit-free gym registration.

Launch forwards `--checkpoint` and `--policy_config` to each program child and
robot observer, including `--mock`: zero actions still need verified robot assets.
Direct child invocations supply the same pair. Standalone tools without a run bind
no trees, and an adopted reader fails at `tree_root` rather than using package files.
Portable cfg references use `asset-tree://<tree>/<relpath>` through
`dextrah.assets.tree_paths.tree_path`; resolution leaves the recorded cfg unchanged.
Production tasks declare their trees in `gym_setup.py` (`asset_trees=`) and
recipes pin them under `assets:`.

Deployment reads the recorded asset folders through Hugging Face's native cache,
`HF_HUB_CACHE` (default `~/.cache/huggingface/hub`). Public asset downloads need no token.
Prefill the recorded commits before using `HF_HUB_OFFLINE=1` on an offline machine.
Fabrics-sim pins must match the checkout's robot table; a mismatch requires the training
checkout. Historical HF records are read by their immutable roots.

### Action chunks

Single-process deployment executes chunked policies one control action per
tick, with policy inference at chunk boundaries. Single-action checkpoints
retain their existing interface.

### Newton sim deployment

The sim plant reconstructs physics and renderer presets from the run's saved
`env_hydra_args.txt`, including explicit paths such as
`env.sim.physics=newton_mjwarp`.

The deployment launcher restores the run's effective training seed from its
`dex_rl_exp.yaml`: `seed`, followed by its saved `env.seed` and
environment-argument overrides, in training order.
This applies to PhysX and Newton alike: launches reuse the run's random seed
instead of choosing a fresh spawn sequence. This does not guarantee identical
trajectories across physics backends or hardware.
An explicit deployment `--seed` overrides that value. Older artifacts with a missing or
unresolved seed require `--seed`; the launcher does not invent one.

The sim worker boots the runtime the run trained on, as training does
(`SimulationRuntime`). A run on PhysX or Isaac RTX needs Kit: the worker
resolves the run's config, then restarts once into a process that starts Kit
first. A run on Newton with `renderer=ovrtx` or `renderer=newton_renderer`
starts no Kit, which OVRTX cannot share a process with. `--gui` is the Kit
viewport, so the worker refuses it on an OVRTX run.

A simulator's first step can take seconds: under Newton it captures the
solver's graph, and compiles its Warp kernels when the machine's kernel cache
is cold. The worker takes that step on the seeds and resets again before it
creates a region, so the robot process never reads a clock that stalls on it,
and the boot state is a reset's.

The plant smoke takes a run's backend as env arguments (`python -m
tests.program_shm_smoke --env-arg physics=newton_mjwarp --env-arg
renderer=ovrtx ...`). The foveated clutter lift's plant passes it on Newton
with OVRTX and with the Newton renderer; no other head's camera transport has
been run under either renderer.

## Program deployment plan schema

A program task's run carries `deployment_plan.json`, which
`export_deployment_plan` (`src/dextrah/program/deploy.py`) writes at training
start. The plan carries:

- `plan_digest`: the declaration digest
  (`plan_declaration_digest`, `v2:`-prefixed) that every checkpoint sidecar also
  records.
- `graph`, `entry_order`, and per process `members`, `inputs`, `outputs`,
  `entries`, `frozen`, `frozen_nominals` and `privileged`.
- Per process with operator-selected inputs, `commanded`: a map from port to
  `{choices, digest, stated_as}`. `choices` lists the ordered choices, `digest`
  identifies that ordering, and `stated_as` names the identity the policy checks.
  Processes without commanded inputs omit this block.
- Per process, an entry for every port in each of these maps:
  - `input_shapes`/`output_shapes`: the per-env shape, i.e. the training
    buffer's shape without the batch dimension. Deployment serves
    `(1, *shape)`.
  - `input_dtypes`/`output_dtypes`: the dtype as `torch.dtype` prints it, e.g.
    `torch.uint8`.
- `unbatched_ports`: the ports whose buffer is a 0-d scalar shared by every
  env. Each is recorded with shape `[]` and served as `()`.
- `camera_records`: one record per RGB camera input (`img_<stream>_raw`) of a
  robot process, keyed by port. A record holds the training-time calibration:
  `stream`, the identified `cell_camera`, `mounted` and its `link`, the
  nominal `pos`/`quat_xyzw` (base frame for a fixed camera, link frame for a
  mounted one), the render `height`/`width`, the rendered `intrinsic_matrix`
  with its `intrinsics_source_resolution` (both `null` for a pinhole camera),
  `focal_length_mm` and `horizontal_aperture_mm`. An OpenCV fisheye camera also records
  `fisheye: {coefficients: [k1, k2, k3, k4], max_fov_deg: ...}`; a pinhole camera's
  record has no `fisheye` key, so pinhole records and their digests are unchanged. The
  host decodes the entry into the camera's lens and refuses one that differs from the cell
  camera's.
- `camera_pairs`: the rig's declared capture-timing pairs as `[earlier_port,
  later_port]` lists, in declaration order (`[]` when the rig declares none).

Every plan requires both camera keys, including camera-free plans (`{}` and `[]`).
Plans predating camera records must be exported again from the recorded run;
the loader names each missing key. There is no plan format version or compatibility set.

The export fails at training start on a port that has no buffer to read a shape
and dtype from. A producer that no training reader computes declares its
`OutTensor` shape and dtype.

The `sim` process's `members` are the nodes no robot process claims, excluding
each stand-in's served node and every node wired downstream of it.
`validate_deployment` refuses a plan in which one of them reads a robot
member's product that the producing process does not declare among its
outputs: no stream and no seed could carry it to the deployed sim. The message
names the ref and the producing process.

The RS FMB vision and visuotactile students export noisy FK
position for their sim-side teacher. Their trimmed teacher layouts require no
FK velocity port. This changes their `plan_digest`; plans carrying the retired
velocity port must be replayed with their recorded source revision. The SHM
layout is unchanged.

`src/dextrah/deployment/program/schema.py` holds the checks the program robot host runs
on its plan at load.
The program host refuses (`PlanSchemaError`):
- a plan missing a required field above, including either camera key;
- a present `commanded` block that is empty or malformed, whose choices are not
  distinct non-empty strings, whose digest disagrees with those choices, or whose
  `stated_as` is empty or conflicts with another statement;
- a commanded port that is not a non-frozen batched scalar `torch.int64` input,
  or commanded inputs that differ from the running declaration;
- a camera record that is not a mapping or is missing a required field,
  a camera input without a record or a record for no camera input;
- a record whose `stream` disagrees with its port name, whose
  `[height, width, 3]` disagrees with its port's input shape, or a camera port
  whose input dtype is not `torch.uint8`;
- a camera pair that does not name two declared cameras earlier-first, that
  puts a stream in two pair slots or pairs unequal render sizes (a pair's
  geometric parents are unconstrained: a fixed and a link-mounted camera may pair);
- a non-mapping plan, `processes`, process, `inputs`/`outputs` or shape/dtype map,
  or a shape that is not a list of non-negative integers (a JSON `true` is not one);
- a shape or dtype map that misses a declared port or names an undeclared one;
- a dtype torch does not name;
- an unbatched port with a non-empty shape;
- a plan whose `plan_digest` is not the running declaration's. The message names
  both digests. A digest from before `v2` is refused the same way.

Every refusal states the one fix: re-export the plan from the recorded run (a
retrain, or the training entry's plan export). No missing field is defaulted.

The schema does not validate calibration numbers individually (for example,
quaternion norm or positive focal length). The launcher's cell check below
compares the recorded pose/link and calibration with the selected cell camera.

The checkpoint sidecar format and `env_hydra_args.txt` are unchanged.

## Program robot host

Program playback and deployment use the current `env.cameras.<stream>.*`
schema. Retired `env.camera_cfg.*` and `env.wrist_camera_cfg.*` keys are
refused in both saved configuration and CLI overrides, without translation.
Runs recorded with those program fields require their original source bundle.

Plans naming the old `camera`/`image_preproc` nodes likewise require their
recorded source bundle; program identities are not rewritten. Regenerate a
plan/sidecar only after verifying the checkpoint against the current graph
and layouts. The plan digest gate remains authoritative.

`program/host.py` exposes `RobotHost` and `ProgramRobotHost`. The latter rebuilds
one union of the plan's robot processes through the task's own program builder,
using `program_scaffold` without Kit. It loads through the schema and checks the
running declaration digest and recorded nominals. Inputs produced by another
robot process remain wired inside the union. The host allocates the other input
buffers (device streams, frozen values, actions and operator targets) from
`input_specs`, then checks each rebuilt output against `output_specs` after
setup. A shape or dtype mismatch names the port and process. Frozen values come
from the plan's nominals or the checkpoint sidecar through
`resolve_frozen_statics`; missing values fail with their port names. Every
declared device feed must be supplied explicitly, including wrist images and
tactile streams when declared.

The program must expose a `policy` observation group. Each channel's ref must
come from a member of the robot processes or be a declared input of one;
construction rejects an unavailable ref, naming the channel. This check uses
the producer ref, so observation channels can read streamed inputs directly.

`program/robot_loop.run(host, plant, ...)` blocks in the caller's thread. Each
tick gates on `plant.cpp_seq` with `TickPacer`'s fractional carry, performs one
locked plant read, stages measured joints, calls the optional `commands`
callback, applies any reset, stages feeds, runs the host and writes one
position/velocity command. In policy mode the host computes observations,
forwards the driver, passes this tick's actions to
`pre_physics_step`, and integrates the fabric once. It never runs rewards or
dones. The first measured joint read also resets the host, seeding the fabric
before the first command on both episodic and ordinary plants. Episodic commands
carry the reset sequence from the same locked read.

`commands` runs once per tick on the loop's thread after joint staging and
before reset or computation. `set_mode` called there is immediate, so entering
policy re-seeds the fabric from this tick's measured joints.

Every feed must deliver at startup and after each reset before the loop writes.
A reset accepts only frames stamped at or after the reset's wall timestamp.
All feeds share `reset_feed_timeout_s`, a monotonic wall-time deadline because
the plant may be paused awaiting a command. During ordinary ticks, strictly
newer stamps refresh feed age; `feed_stale_s` measures age in plant time from
sequence deltas, including dropped ticks. A stale or missing feed is fatal and
names the port. `gate_stall_fatal` makes the plant-clock stall monitor raise;
the launcher leaves it off on the sim plant. The caller owns the plant and feed
lifetimes.

Modes derive from the plan's `Sourced` ports: each source they name is a mode.
The host boots the mode its caller names (`boot`, required): the launcher boots
`policy`, and the host refuses a boot that is not one of the plan's sources. A port's `initial` is
the source it stays on in a mode that names none for it; it does not pick the
robot process's boot. The operator modes (`cortex`, and `home` when the plan
declares its home target) stay in the host because they are part of the trained
plan, whose schema and digest are unchanged; no process in this tree selects one.
Operator modes pin operator targets on the destination refs and run only
the fabric; policy mode unpins them and runs inference. Entering policy resets
the driver, clears previous actions and re-seeds the fabric from measured joints.
The home mode selects the fabric's cspace attractor; the other modes restore
its pose attractor. GPU
execution uses captured ticks with mode selection outside capture; CPU execution
is eager.

## Program sim plant

`program/sim_worker.py` is the plant side of the protocol contracts below for a
program task. It builds the task's `DexProgramEnv` with the plan's `sim` process
as its deploy build (`cfg.deploy_build = deploy_build_for(plan, "sim")`). It
serves the program robot host over an episodic robot region, one camera region
per camera stream, the TacMap ZMQ stream and one stream region per other device
stream:

```bash
python -m dextrah.deployment.program.sim_worker --task <program id> \
    --plan <deployment_plan.json> --sidecar <checkpoint>_meta.pkl \
    --env_hydra_args <env_hydra_args.txt> --shm_name <name> --device cuda:0 \
    --seed <seed> --lockstep off|step --bind_address <address> \
    [--tactile_port <port>] [--steps <n>] \
    [--num_episodes <n>] [--gui] \
    [--truth_port <port> --truth_hz <positive rate>]
```

`--truth_port` and `--truth_hz` must be given together, and need an
object-pose-producing sim process.

Every value comes from the plan, the checkpoint sidecar or the run's env
arguments through `program_scaffold`; no agent yaml is read. The table pose is
the plan's `table_transforms` nominal. `--lockstep` has no default here (the launcher's is `off`; see "Adoption timing: two
modes"). Once the env has taken its first step and reset, and the boot state is
published, the worker prints
`PROGRAM_SIM_READY`, naming the mode; at exit it prints `PROGRAM_SIM_COUNTS`
and its step, wait, adoption, drop, stale and reset counts, its lag
histogram and its episode and success counts as JSON.

**Episodes.** The plant counts episodes by the task's success truncation (time
in the success region reached `success_timeout`), latched over the episode,
counted at its done step (`program/episodes.py`).
The signal is the plan's `sim` output `success`; a plan without it is refused at
setup, naming the plan (re-export it). The plant reads it raw, before any
resolving read, since the done env resets inside the step.
Only episodes that begin after the robot's first adopted command count; the
boot grace and the episode the first command lands in are not policy episodes.
Each counted episode prints `episode=<i> env=<e> steps=<s> success=0|1
rate=<successes>/<i>`; `<s>` counts physics steps.
`--num_episodes <n>` stops the plant after `n` counted episodes.

**Ports and regions.** The device streams are the robot processes' inputs that
are neither `Sourced` nor frozen and that a sim member produces:
- `q` / `qd` go to the robot region `<shm_name>`
  (`robot_type_for_profile(profile.name)`, the profile's joint names,
  `episodic=True`). A port reading a joint ref (the fabric's seed) shares it.
- Each plan camera port (`img_<stream>_raw`, `contract.camera_stream`) gets a
  `SimCameraSharedMemory` region named `<shm_name>_<port>`, i.e.
  `/dev/shm/shm_<shm_name>_<port>`. The name is the robot-side plan port name,
  which is the rule the feed receivers bind; they read it with `CameraShmClient`
  (**SHM command/reset layout**, below). A camera port whose spec is not a
  `(1, H, W, 3)` uint8 frame is refused. Every region of one cycle carries the
  one monotonic stamp the worker reads after rendering, so the robot pairs a
  declared stereo pair's two regions on equal stamps.
- `sharpa_tactile_deform_raw` is sent as `pack_zmq_frame` messages (the camera
  wire, below) on a PUSH socket to `--tactile_port`. A TacMap stream without the
  port, or the port without a stream, is refused.
- Any other device stream (the foveated policy's `instruction_index`) gets a
  stream region named `<shm_name>_<port>` of the port's recorded shape and
  dtype (**Stream regions**, below), written each cycle under the cameras' stamp.

The robot commands the joint targets alone. Every other robot output a sim
member reads stays at its seed.
A plan without a `sim` process is refused.

**Foveated camera capture.** A deployed foveated run's camera sends its lens's whole frame
on plan port `img_left_raw`, at the cell camera's calibrated size (1920x1200 for
`basler_center`), from the sim plant's region `<shm_name>_<port>`. The
policy process samples the foveated image out of that frame at the policy's gaze
(`nodes/retina_sampler.py`), with the cell camera's lens and the size and magnification of
the run's `env.foveated_camera`.

`env.foveated_camera.pool_enabled_deploy` anti-aliases the deployed image: the sampler takes
`pool_res_mult` samples per side for each sample of the image and averages them. The foveated
clutter lift deploys pooled at 2.

**Seeding.** Every sim input is pinned before the env's dry cycle to zeros of its
plan shape and dtype. The one exception is the joint position target, which is
seeded with the profile's `home_position`. That seed is refused unless its width
is the target's and its arm slice equals the plan's frozen `home_target` nominal;
the refusal names both. A robot attaching at boot therefore reads home, not
zeros.

**Hold on reset.** After every env reset, including the boot reset, the target
becomes the published post-reset `q` with zero velocity. It keeps the pre-reset
target from staying in force until the robot's paired post-reset command.

**ADR.** The level is the sidecar's `adr_level`. It reaches the cfg as the
trailing tokens `env.starting_adr_increments=<level>` and
`env.enable_adr_advancement=False`. The plant also clears `start_at_max_adr`
before validation, so its max-start pin cannot replace the
checkpoint's level during validation or graph construction. The training cfg's
flag precedence is unchanged. The tokens and the post-build check below are
`replay_adr_pin` / `check_replay_adr_pin` (`training/teacher_adr.py`); the
other host that rebuilds a distillation student's env, `scripts/rl/play.py
--wandb_run`, pins and checks it the same way, because training's
teacher-level pin is a cfg write the run's `env_hydra_args.txt` does not record.

The plant refuses (with no default substituted) when:
- the sidecar is missing;
- `adr_level` is missing, non-finite or non-integral;
- the level is outside the curriculum (the cfg's refusal, re-raised naming the
  sidecar and the level);
- the reconstructed cfg moves the start off the sidecar's level or enables
  advancement.

The plant never advances the curriculum. Its first episode already samples the
pinned level. The env constructor's dry cycle runs the SIM process's
`ADRStepperNode` setup, which applies `DextrahADR.set_num_increments(start)` to
the event ranges, before the plant's boot `env.reset()`
(`tests/program/test_program_adr_start.py`).

**Timing.** The plant runs `env.decimation=1` and bumps `cpp_seq` once per
physics step, so `cpp_seq_hz = 1 / sim.dt` and the robot's gate is the run's
decimation `D`. The cfg re-derives the episode length and the success dwell
from the decimation, so their durations in seconds hold. The ADR patience
(`min_steps_for_dr_change`) and the physics-DR reset dwell
(`physics_reset_dwell`) are stated env-step counts, so the plant states each
times `D`. The plant runs in one of two modes
(`--lockstep`, "Adoption timing: two modes"): `off`, the launcher's default,
free-runs; `step` pairs each control boundary with the robot's command.

The sim process's once-per-env-step entries run once per physics step.
These are the dones, the success
accounting and the measurement-noise draws. A done can therefore land between
two control boundaries. Training is unchanged.

**One physics step `n`.** In order:
1. The command, by mode (see "Adoption timing: two modes"). Under `off`, before
   every physics step, the newest command if the robot wrote one since the last
   check. Under `step`, at a control boundary, the count `n` the robot reads
   next, the command whose `cmd_read_seq` is `n`. The plant adopts it when its
   `cmd_reset_seq` equals the current `reset_seq` and drops (and counts) it
   otherwise. A command without velocity adopts zero velocity.
   - Under `step`, before the robot's first command the plant free-runs on the
     held target (boot grace), checking for a command before every physics
     step.
   - After it, a boundary waits for the paired command. A wait longer than
     5 s raises `TimeoutError` naming the seq. Under `off` the plant never
     waits.
   - The robot writes the command, its `cmd_read_seq` and `cmd_reset_seq` and
     the `py_cmd_seq` bump in one locked write. The plant reads both seqs and
     the command, then `py_cmd_seq` again, and repeats until the seq has not
     moved across its reads. What it records then belongs to one command, even
     when a write lands mid-read.
2. One `env.step`. If the env reset, `reset_seq` increments, the done mask
   becomes `1` (one env, bit 0), `reset_wall_ns` takes `time.time_ns()`, and the
   target holds.
3. The TacMap frame (a full pipe drops it), then every camera region and every
   stream region, then exactly one `write_all_episodic`. The `cpp_seq` bump in that single locked
   write tells the robot that the step's frames are already out.

**Adoption timing: two modes.** The plant runs in one of two modes: `off`,
free-run, and `step`, lockstep. The launcher's `--lockstep` chooses, default
`off`; the worker's `--lockstep` has no default. With every command the robot writes
`cmd_read_seq`: the `cpp_seq` of the state it computed the command from, in the
same locked write as the command and its `cmd_reset_seq`. The robot is the same
in both modes; only the plant's use of that counter differs. Under `step` it
pairs each boundary with the command computed from the state the robot read.
Under `off` the plant reads it only to measure how stale each adopted command
was.

**`off` (the default): free-run.** The plant never waits and has no stall
timeout. Before every physics step it checks `py_cmd_seq`. If the robot wrote
since the last check, the plant reads the newest command and adopts it, or drops
it as below. A command therefore acts from the first physics step that begins after it lands, whatever
the count. Of two commands landing between two checks, the newer is adopted.

- **Lag.** `cmd_read_seq` decides nothing. An adopted command's lag is the
  plant's last publish minus its `cmd_read_seq`, in physics steps. It is 0 when
  the command lands before the plant's next physics step, and more when the plant
  has stepped on. A command read from an earlier publish is counted stale and is
  still adopted. A `cmd_read_seq` past the plant's last publish still raises
  `RuntimeError`.
- **Reset.** A done holds the post-reset joints ("Hold on reset"). A command the
  robot computed before the reset and that lands after it carries the old
  `cmd_reset_seq`. It is dropped and counted, so the hold stays until a command
  computed from a post-reset state is adopted.
  A reset drops at most two commands: the one in flight when the reset step
  begins and, when the plant has outrun the robot, the one the robot then reads
  from the last pre-reset publish while the reset step is still running. The
  robot's next read is `D` counts on, past the reset's publish.
- **Speed.** Free-run means unthrottled: the plant steps as fast as the
  simulator runs. It is not paced to real time; its only sleep is inside the
  lockstep wait. On a fast host the plant can outrun the robot. The robot's
  `TickPacer` then drops the overshoot and re-bases. That is the mode's behaviour, measured by
  the lag counts, never a fault to retry.
- **Attach.** A plant that never waits cannot hold the robot's gate. The robot
  attaches at any phase and its gate advances on `cpp_seq` alone.

**`step`: lockstep.** The plant adopts a command only before the physics step
that follows the publish it was computed from, so a command acts on the next
physics step, as in training. The decision boundary therefore sits where the
robot read, never on a fixed step phase.

- **Boot.** Before the robot's first command the plant free-runs on the held
  target. It checks for a command before every physics step. The first command
  ends boot grace, whatever count it was read at.
- **Pairing.** Once booted, the plant stops before stepping past the count the
  robot reads next, `due`, and waits there for the newest command:
  - `cmd_read_seq == due`: adopted. The next `due` is `D` counts on.
  - `cmd_read_seq` lower: stale. It is counted and never adopted. The robot
    reads next `D` counts after that read, so `due` moves there. If that count
    is not out yet, the plant steps on to it, holding its target. Otherwise it
    keeps waiting where it stands.
  - `cmd_read_seq` past the plant's last publish: `RuntimeError`. The robot
    cannot have read a state the plant has not published.
  - A wait longer than 5 s raises `TimeoutError` naming the seq.
- **Reset.** A done between two `due` counts is in the state the robot reads at
  the next one. The paired command therefore carries the new `reset_seq` and is
  adopted. The provenance check stays as a guard: a paired command from another
  reset is dropped and counted.
- **Stale at boot.** A robot that keeps up at boot leaves at most one stale
  command: its first, computed from a publish the free-running plant had
  already stepped past. That costs the home target one more control period. A
  robot that falls behind during boot free-run leaves at most two.

The robot's gate (`TickPacer`) takes its phase from the count at which the robot
attaches. Under `step` the plant takes its boundaries from the robot's reads,
and once booted it cannot publish past the count the robot reads next. So no
attach phase leaves a command in flight or a lag of `D - p` steps, and the
robot's gate never sees a count late enough to re-base. The former regimes (a)
and (b) cannot occur, nor can the late-robot move between them.

**Counters.** `PROGRAM_SIM_COUNTS` carries the same fields in both modes:
- `waits`: `step` boundaries at which the paired command was not in yet. A
  boundary counts once, even if a stale command lands during its wait. It reads
  0 under `off`.
- `adopted`: commands taken. Under `step`, the paired command, one per boundary
  after boot. Under `off`, each newest command from the current reset.
- `stale`: commands computed from an earlier publish. Under `step` they are
  never adopted. Under `off` they are adopted, or dropped by provenance.
- `dropped`: commands from another reset. It reads 0 in any `step` run. Under
  `off` it counts the reset window, at most two per reset.
- `lags`: adopted commands by lag in physics steps, as JSON
  `{"<lag>": <count>}`. Under `step` it is always `{"0": <adopted>}`. Under
  `off` it is the run's measurement.
- `episodes`, `successes`: the counted episodes and their successes
  ("Episodes" above); `resets` counts every reset.

Parity effect, declared, `--lockstep step`: program sim plant only. A deployed program student now acts on the state
it read, as in training. The robot's first command after boot may be counted
stale and is not adopted. The episodic block grows by one int64, `cmd_read_seq`,
past `cmd_reset_seq`. Both Python processes therefore run the same `sim_shm.py`,
and a live region created by older code is refused by its size. The C++ layout
(`_SHM_SIZE`) and the Sharpa composite (`_SHM_SIZE_SHARPA`) are unchanged, and
there are no training changes.

Under `--lockstep off` (the default), a deployed program student acts on the newest command, which may be
computed from an older state than the plant's last publish: a lag of one or more
physics steps whenever the plant steps on before the command lands, counted in
`lags`. A command the robot computed before a reset is dropped, so the hold stays
until a command computed from a post-reset state is adopted. The plant never
waits, so a stopped robot leaves it running on its last target. The episodic block, the robot process and training are the same as
under `step`.

## Program launch

`python -m dextrah.deployment.launch --config <yaml>` deploys a program run end
to end. The launcher resolves the run as for any run (the cache under
`cache_root`, wandb on a miss), then requires its `deployment_plan.json`: a run
without one is refused, naming the file. A program run must carry its checkpoint, the checkpoint's
`_meta.pkl` sidecar, `deployment_manifest.yaml`, `env_hydra_args.txt` and
`configs/dex_rl_exp.yaml`; each absence is named, and there is no fallback
(`artifacts.program_run`).

```bash
python -m dextrah.deployment.launch --config configs/local/deploy.yaml \
    [--process sim|robot|viser] [--print-plan] [--mock] [--seed <n>] \
    [--lockstep off|step] [--num_ticks <n>] [--num_episodes <n>] [--gui] \
    [--loop_timing <n>]
```

Operator flags, refused where they mean nothing (`program/launch.py`
`loop_timing_refusals`, `sim_view_refusals`):

- `--gui` (the sim worker): the worker opens the Kit viewport instead of
  running headless; an OVRTX run, which runs without Kit, refuses it. The yaml
  `sim:` key stays refused; the viewport is this flag.
- `--loop_timing <n>` (the robot process): every `n` ticks the loop prints the
  tick rate and the wall-clock mean of each section (`gate`, `read`,
  `commands`, `feeds`, `tick` up to the targets' copy to the host, `write`).
  Host clock only: it adds no device sync, so `tick` includes whatever GPU work
  the copy waits for. The rate is the inverse of the reported window's mean
  total, with section and total times ending at the same final write timestamp.
  `resets` counts ticks containing a host reset, including startup, SHM reset
  events and commands that enter policy mode. Those lines include reset work
  and, at startup or SHM reset, the blocking first-frame wait and warm-up. Reporting
  overhead is included in the following window's gate interval.

`program/launch.py` holds the program half. The launcher
spawns the program sim worker (above) with the run's task, plan, sidecar, env
arguments file, `robot_shm`, `device`, seed (`--seed`, else the run's
recorded seed; a run without one needs `--seed`) and mode (`--lockstep`,
default `off`: free-run), then the robot process:

```bash
python -m dextrah.deployment.program.launch --task <program id> \
    --plan <deployment_plan.json> --sidecar <checkpoint>_meta.pkl \
    --env_hydra_args <env_hydra_args.txt> --manifest <deployment_manifest.yaml> \
    --shm_name <name> --device cuda:0 --bind_address <address> \
    (--mock | --checkpoint <checkpoint> --policy_config <dex_rl_exp.yaml>) \
    [--camera_port <cell camera key>=<port> ...] \
    [--tactile_port <port>] [--num_ticks <n>]
```

The robot process scaffolds the env from the run's env arguments and refuses a
manifest whose `physics_dt` / `env_decimation` differ from the scaffold's
`sim.dt` / `decimation`. It loads the sidecar and binds the plan's device
streams (`launch.bind_feeds`): one `camera_feeds.PairedCameraFeed` per stereo
pair the plan declares, one `ShmCameraFeed` or `ZmqFeed` (`zmq_camera`) per
other camera (on its `<shm_name>_<port>` camera region, or on its `--camera_port`
below), one more `ZmqFeed` (`program/feeds.tactile_feed`) on the
TacMap port and one `program/feeds.ShmStreamFeed` per other device stream, on the
sim plant's `<shm_name>_<port>` stream region (the foveated policy's
`instruction_index`).
A feed may deliver several ports (a pair delivers both eyes, or
neither, under one stamp); the host refuses feeds whose ports miss, exceed or
repeat the plan's device streams. It builds `ProgramRobotHost`, whose `make_driver` factory
builds the `DexRLPolicyDriver` (the zero-action `MockDriver` under `--mock`)
once, after program setup, from the host's policy observations. It waits for
the plant's region and first state, then runs `robot_loop.run` (episodic,
`seq_per_tick` = the decimation), the stall monitor reporting, never fatal,
on `play_robot`'s sensor budgets: `feed_stale_s` is
`STALE_SENSOR_TIMEOUT_S`, a fixed 0.2 s without a new frame on any feed,
measured in plant time whatever the policy rate or decimation, and
`reset_feed_timeout_s` is `POST_RESET_SENSOR_TIMEOUT_S`, the 5 s wall-time
wait for every feed at startup and after each reset. `--num_ticks` stops
it after `n` ticks; without it the robot runs until stopped. It takes no
episode count: the sim worker alone counts the policy's episodes and stops on
them, so the launcher passes `--num_episodes` to the sim worker and refuses it
with any other `--process`. A full launch ends the robot with the plant; a
robot started in its own terminal runs until stopped. At exit it prints
`PROGRAM_ROBOT_COUNTS` with its tick and reset counts and `PROGRAM_ROBOT_FEEDS`
with each feed's delivered frame count and newest stamp, as JSON. Any child
ending ends the launch; the launcher then prints `PROGRAM_LAUNCH_EXITS` with
every child's exit code. The sim worker stops after `--num_episodes` counted
episodes, else runs until the launcher's SIGINT, which sets a flag its loop checks every physics step (Kit
swallows an interrupt raised inside its own step, where a free-running plant
almost always is), then prints `PROGRAM_SIM_COUNTS` and exits.

The yaml carries machine facts only: `wandb`, `plant` (`sim`), `device`, `robot_shm`,
`bind_address` (always required, never defaulted: the IPv4 address of the interface every
camera, TacMap and Viser socket of the run binds and its local processes dial;
`127.0.0.1` when every peer runs on this machine; unset, blank, `???`, an interface or host
name, `*`, `0.0.0.0` and IPv6 are refused naming the key),
`cameras` (`{}`: each plan camera is the sim plant's SHM region), the optional
`cache_root`, `tactile: {port: <port>}` exactly when the plan
streams TacMap (both processes, or two terminals under `--process`, agree on
that port), and the blocks of the next subsection:
`cameras: {<cell camera key>: <port>, ...}`, `viser` and the
`cell` they need. Everything else is refused by name, in one message: every
other key (`adr_custom_cfg_dict`, `node_config_overrides`, `sim`, ...), a
`cameras` block that is neither, any other `tactile` key (`transport: zmq`
included, never translated) or a
`tactile` that is not a mapping (a bare `tactile:`) and a `--process` the yaml spawns no
process for.
A plan-nominal speed is checked against its declared `frozen_ranges` by the
launcher and `ProgramRobotHost` before pinning.
No registered task declares a plan-nominal speed today. Snapshot speeds and privileged simulator processes
are exempt. This checks exporter mistakes against the plan's own bounds; it
does not authenticate an edited plan. Both endpoints are included, compared in
the port's dtype. An out-of-range nominal or a nominal speed without a range is
refused, joining the launcher's collected message. Older nominal-speed plans need re-exporting
from the recorded run; checkpoint samples cannot recover the declared bounds.
Plans without nominal speeds need no re-export. There is no Cartesian speed cap.

`configs/deploy/program_ka_sim.yaml` is a template: it names no `wandb.run` and
ships `wandb.entity: ???`, and resolution refuses, naming the key. Beside it, `program_rs_sim.yaml` states the
Rizon-Sharpa sim plant's machine facts with `wandb.run: ???`, which resolution refuses until a
run is named. Deploy from a copy under the git-ignored `configs/local/` (an edited tracked
template makes later cluster submissions refuse the checkout). A local run deploys by pointing
`cache_root` at the directory holding its train-logs dir and `wandb.run` at that dir's name;
`wandb.entity` is still required (resolution refuses `???` before it reads `cache_root`).

The launch adds no training or SHM-layout change (the episodic block's
`cmd_read_seq` is the sim plant's, above).

**A foveated run.** A foveated run
(`configs/train/clutter_lift/rizon_sharpa_clutter_lift_foveated_ppo.yaml`) deploys from
`program_rs_sim.yaml`. Its camera region carries the lens's whole frame at the cell camera's
calibrated size (1920x1200 for `basler_center`), and the policy samples the foveated image
out of the newest frame at its gaze (**Foveated camera capture**, above). The sim plant
draws an instruction with each episode, publishes it on its stream region and refuses an
`instruction` key.

The robot's environment needs the two extras training's does: dex's `foveated` and dex-rl's
`language`. The first launch fetches the encoder's checkpoint
(`env.frozen_vision_encoder.weights`) into the Hugging Face hub cache, or reads the FOVI
run folder the run named, at the same path. It also encodes the run's instructions with
`nvidia/Cosmos3-Edge` into `~/.cache/dex_rl/instructions`.

### Program clients

The launcher honours two blocks, each needing `cell:` (below):

- `cameras: {<cell camera key>: <port>, ...}`: one integer
  port per camera the run uses, keyed by the cell's camera key (`left`,
  `right`, `center`, `basler_center`, `wrist`, as the cell declares;
  `deployment/cameras.py`
  `bind_yaml_cameras`), no other key (`input_resolution`: the host resizes no
  frame). A plan records each camera's cell camera
  (`camera_records`), so the key names the physical device whatever the plan
  port; the retired `left_port`/`right_port`/`wrist_port` keys are refused
  with their successor, as are a block on a plan that streams no camera, a key
  for a camera the run does not use, a missing one and a port another service
  of the launch binds (TacMap, viser). The robot gets one
  `--camera_port <cell camera key>=<port>` per camera and binds each on
  `bind_address`, where the publishers connect. Start the camera publishers first, then start the dextrah launcher. Publishers send the two-part message below;
  header dimensions must equal the recorded size. No launch-generated spec,
  token, serial or publisher calibration handshake is required. On `plant: sim`
  the worker's cameras stay in SHM; configured ZMQ cameras come from outside
  publishers.

- `viser:`, for a stereo plan only: the robot publishes the observer's
  two streams (`--viser_policy_port --viser_collision_port
  --viser_publish_hz`) from its `commands` callback. The policy frame holds
  the staged joints, a preview of each of the plan's two cameras, the
  driver's prediction when it has the head and the staged TacMap; the
  collision frame holds the program fabric's collision state, its camera
  boxes at their nominal poses. A frame therefore shows the previous tick's
  outputs. A preview is the camera's latest staged frame (the previous
  tick's: `commands` runs before the tick stages its cameras) through its
  stream's own policy conversion (`ImagePreprocNode.policy_image`: BCHW float
  /255, rotated 180° where the stream's mounting says so; an RGB stream has no
  `vertical` flip), computed at publish. The loop stages every frame in every
  mode, so the panels are live before any policy mode; `policy_active` says
  whether the prediction is current. The launcher spawns `play_viser
  --plan --cell --task --env_hydra_args` with the yaml's ports. A plan whose
  cameras are not `img_left_raw` and `img_right_raw` is refused: the
  observer's scene draws both eyes at fixed poses, and a wrist camera rides
  its link; the launcher refuses before any spawn. A wrist view in the
  observer is a deployment follow-up. An optional `truth_port` (`plant: sim`,
  a plan whose sim process computes `object_state`) has the sim worker publish
  the object's pose, in the prediction's frame (env-relative, robot base
  height subtracted, rotation XYZW), as one latest-wins frame at
  `publish_hz`; the observer draws it as the "Simulation ground truth" frame
  beside the prediction, visible from its first frame until toggled off.
  The streams bind `bind_address` and, like the browser server on `host`,
  have no authentication: a `bind_address` other than `127.0.0.1` belongs on
  an isolated network. `host` places only the browser server.


The robot process boots `policy`: the network drives from the first tick, the
fabric seeded from the first measured read. A plan whose `Sourced` ports name no
`policy` source is refused.

`cell:` is a machine fact with no default, required with either block: a
robot's profile name, the key of the robots index `dextrah.robots.ROBOT_CELLS`
(`kuka_allegro`, `rizon4s_sharpa`, `droid_fr3`). The Rizon-Sharpa cell was `rizon_sharpa`
until the index; that name is refused with its successor, never aliased, so a
yaml or a `--cell` from before says `rizon4s_sharpa` now.
Before any spawn the program launcher
holds it against the plan: the joint count, and the plan's `tactile_record`
(`finger_order`, `driver_finger_order`, `anchor_link_names`, `blur`) against the active hand's
`TactileRigCfg` (`active_hand(cell.profile_cfg)`, `launch.check_tactile`).
It also holds each camera
the plan records (`camera_records`, `cameras.program_cameras`) against the
cell: each record's `cell_camera` key selects one cell camera directly. Its
recorded pose is compared to that camera's `robot_T_cam` for a fixed camera,
or `parent_T_cam` and parent link for a mounted camera, within
`CALIBRATION_ATOL` = 1e-6 (a quaternion round trip). A recorded measured `K`
must equal the selected cell camera's in the output grid. An unknown key,
a pose/link mismatch, two ports on one cell camera and a changed `K` are
refused in one message naming each port. Other cell cameras with identical
calibrations do not make the selected key ambiguous. The observer repeats the
camera check.

## Protocol contracts

These are cross-component wire contracts — the sim plant, robot-control's C++ driver
(whose SHM layout `sim_shm.py` matches) and the camera publishers must move in
lockstep with them.

**Plant clock gate.** The robot process gates each tick on the plant clock: `cpp_seq`
must advance `control_dt x cpp_seq_hz` counts, with fractional carry. The sim plant
bumps the counter once per physics step, so the gate is exactly `env_decimation`.
A batched simulator publication advances
`cpp_seq` by the number of physics steps represented, not by one worker call.

**SHM command/reset layout.** The robot process writes direct commands
(`py_cmd_position`, `py_cmd_velocity`, `py_cmd_seq`) via `ShmClient` (`sim_shm.py`,
pure Python, matching robot-control's `shared_memory.hpp` at `MAX_JOINTS = 80`; a
region of any other size is refused). The sim plant appends a size-detected
episodic reset block (`reset_seq`, done mask, `reset_wall_ns`, `cmd_reset_seq`,
`cmd_read_seq`) that the C++ driver never reads. The flexiv_sharpa driver appends a `TactileSharedMemory`
block; `ShmClient` accepts that composite size and maps only the base block.
Real-driver layouts are unchanged. Simulator
readiness is published only after initial reset feedback is available.
A camera region follows robot-control's `camera_shared_memory.hpp`: a 336-byte
header, then packed RGB8. `SimCameraSharedMemory` writes it and `CameraShmClient`
reads it, both in `sim_shm.py`, which is the one dextrah statement of both layouts;
deployment imports nothing from robot-control. The reader checks the header once
when it attaches (published, colour enabled, the plan's height and width, the
pixels right after the header and inside the region) and refuses a mismatch by
field. Each read is one seqlock generation of frame number, monotonic stamp and
pixels.

**Stream regions.** A stream region (`sim_shm.StreamSharedMemory`) is the sim
plant's own layout, with no robot-control counterpart: a 24-byte header (`uint64`
seqlock, `uint64` monotonic stamp in ns, `uint64` write count), then one array of
the port's recorded shape and dtype. Its one writer is the plant, which creates
and unlinks every region; the robot attaches and refuses one of another size. A read is one seqlock
generation, and nothing before the first write.

**Normal sensor delivery freshness.** The budget is 0.2 seconds, measured in
elapsed plant time (`cpp_seq` counts), independent of policy
frequency. TacMap is aged like a camera. Startup/reset waits and hardware
watchdog limits are not retuned by this control-frequency change.

**Post-reset sensor freshness.** In episodic deployment, policy execution waits
up to 5 seconds for every configured camera and TacMap feed to produce a frame
newer than `reset_wall_ns`. Missing data is fatal; the reset log reports the
actual wait.

**Image transport (camera -> robot process).** The robot process reads a
two-part ZMQ message: a 16-byte little-endian `<iiq` header
(width, height, epoch timestamp_ns), then the raw RGB uint8 payload.
`camera_feeds.parse_message` reads it through `utils.parse_zmq_frame`; every
message is checked against the artifact's dimensions before staging.
Each socket drains through a one-millisecond settle interval to its newest
frame. Its newest startup stamp must lie within 60 s of host epoch time; older
queued frames are validated and drained before the domain check.
The settle wait runs on every camera socket on every tick, between reading
plant state and writing the command. With two idle sockets, a local 200-tick
measurement took 2.30 ms per stereo tick and 2.27 ms per left + wrist tick.
Include this cost when checking deployment rate and missed ticks.

A declared pair uses `match_pair`: four-frame rings, newest unconsumed left
with its nearest unconsumed right within 8.5 ms, both or neither. The pair
carries the older stamp; independent cameras deliver separately. Program sim
SHM pairs require equal stamps.

Receive sizes and pairs come from the plan's camera records. Program yamls use
cell camera keys and may select sim SHM with an empty mapping.

Start the camera publishers before the launcher. Startup and resets share a 5 s
barrier across cameras and TacMap, and normal delivery age remains 0.2 s.

**TacMap transport (plant -> robot process).** On the program host TacMap is
one more independent camera-shaped stream: the camera wire's two-part message,
its `<iiq` header carrying the map's (width, height, timestamp_ns) and its payload
the `F × H × W` uint8 maps of the plan port, drained to the newest stamp, the
newest startup stamp domain-checked, and aged in plant time like any camera.
A 20-byte header is refused naming the legacy TacMap wire. The plan's
`tactile_record` (`sensors/tactile.py`) records what the maps are: the
`version`, the `finger_order`, the robot driver's finger order
(`driver_finger_order`, the cell rig's), one anchor link per finger, the
`resolution_step` stride of the 240-taxel grid and `blur`; the schema holds the
port's shape and dtype to it, and a plan whose robot process reads
`sharpa_tactile_deform_raw` without one is refused (a visuotactile run from
before the record re-exports its plan). The maps on the port are unblurred
stride samples: `TactilePreprocNode` applies the record's blur on both sides of
the boundary, so a record whose `version` is not the int 2 is refused, and an
older one (exported while the sim source still blurred) names the re-export. The
robot host and the sim plant hold the record to the running task's, every
field, with or without a yaml `cell:` (`scaffold.check_plan_tactile`): a changed
blur or anchor order keeps every shape and the plan digest, so it would
otherwise reach the policy unseen. Sim
publishes after each worker step, including reset steps; feedback sequence deltas
retain the elapsed physics-step count. The sim plant sends the maps in the driver's
finger order and the robot process's `TactileFeed` matches them by name into
`finger_order`. The sim plant stamps the worker's publish time.

### Compatibility Workarounds

**configclass (isaaclab):** Training uses `from isaaclab.utils import configclass`
which requires full Isaac Lab (pxr, warp, etc.). Deployment uses
`src/dextrah/compat/` — a shim that tries real isaaclab first, falls back to a
vendored standalone copy. Three files updated to import from `dextrah.compat`.

**URDF parsing:** `urchin` (the maintained urdfpy fork) — works on modern
numpy without the `np.float` sed patch the urdfpy images needed.

**Robot model at startup:** each deploy entry point calls `profile.load_model()`.
A profile with a USD (Kuka-Allegro and Rizon-Sharpa) parses it once per process,
through `pxr` and newton, and checks its joint set against that parse,
which also supplies the joint limits; its FK nodes then get their own
`Kinematics` buffers over one parse of the same USD for their batch size and device.
The robot process parses no URDF (the sim plant's
env and the viser viewer still read theirs). A URDF profile, including a run pickled before
profiles carried a USD, parses its URDF as before.
