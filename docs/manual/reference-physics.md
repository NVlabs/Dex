# Physics and rendering reference

Selecting the physics backend and renderer for a program task, the Newton twins of the release
recipes, and the Newton prerequisites.

## Physics selection for Kuka and Rizon

Program tasks select `physics=physx` (default) or `physics=newton_mjwarp`.
Choose rendering independently with `renderer=isaacsim_rtx`, `renderer=ovrtx`,
or `renderer=newton_renderer`. Pass selectors after the launcher's `--`, or
put them in a recipe's `hydra_args`. Task values stay explicit:
per-env object spawning (KA/RS reposing) runs unchanged on Newton,
one scaled prototype per world; a catalog fixture stays refused on Newton (it is
authored after cloning). All program families state `env.physics_reset_dwell=0`; a run
that wants less frequent episode-reset physics randomization sets its dwell in
environment steps, for example `env.physics_reset_dwell=3000`. Neither backend
selection nor ADR patience changes this value. KA lift table jitter is explicitly
0.05 m / 5° on both backends.
The release recipes' Newton twins (`*_newton.yaml`, listed in the
[Newton twin table](#newton-twins)) state the selector themselves:

```bash
python -m dextrah.training.launch --smoke --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher_newton.yaml

python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_teacher_newton.yaml \
  -- --wandb_project=<project>
```

Use the same selector key when overriding a custom recipe or dex-rl
experiment: for example, replace its `physics=physx` with
`physics=newton_mjwarp`, and state the narrow phase's triangle-pair capacity
(`env.sim.physics.collision_cfg.max_triangle_pairs`, unset in the preset) for that
scene and env count; an undersized capacity stops the run naming the measured count.
Mixing `physics=`, `presets=`, and explicit paths across those sources can trigger
native preset conflicts.
An experimental renderer is a selector after the launcher's `--` as well:

```bash
python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/kuka_allegro_lift_teacher.yaml \
  -- physics=newton_mjwarp env.sim.physics.collision_cfg.max_triangle_pairs=<capacity> \
     --wandb_project=<project>

python -m dextrah.training.launch --local --num_gpus 1 \
  --recipe_yaml configs/train/lift/rizon_sharpa_lift_distill_stereo_newton.yaml \
  -- renderer=ovrtx --teacher_ckpt=/abs/path/to/teacher.pth --wandb_project=<project>
```

The Newton preset contains the shared Newton settings and a concrete MJWarp
solver configuration. Backend-dependent scene setup reads the resolved
`sim.physics`; it does not infer physics from the task name or renderer.
Only MJWarp is qualified initially. Other Newton solvers need their own
settings, timing validation, and runtime qualification before registration.

Primary vision acceptance uses Isaac RTX at 320x240 with measured intrinsics
and vision ADR. OVRTX and `newton_renderer` are experimental. Rizon fixed-camera
defaults retain measured intrinsics with RTX and select centered projection
with the experimental renderers. The Newton Warp renderer automatically selects
Rizon's robot texture atlas for its UDIM textures. Explicit camera and atlas
overrides remain available; unsupported combinations fail during setup. The
experimental renderers' reduced visual ADR is not equivalent to RTX.

Measured intrinsics and distortion support in OVRTX/Newton Warp remains separate
work. That work must qualify pixel-center conventions, resolution scaling,
stereo and wrist projection, and RGB/depth agreement using the existing rectified
calibration coefficients.

## Newton twins

The recipes below have a Newton twin, `<PhysX twin stem>_newton.yaml`: the
PhysX twin's job with `physics: newton_mjwarp`, a Newton contact block and `_newton`
experiment names, nothing else (`tests/program/test_recipes.py` holds each to its twin).
Every twin states its whole contact block (`default_shape_cfg` ke and kd,
`collision_decimation`), even at the preset's values: these are starting points, which the
Newton parity experiment qualifies. Vision students use their teacher twins' Newton contact.
RS reposing teachers use 0.005 s critically damped contact.
Both FMB chains use that 40000/400/1 bundle: the KA FMB chain's contact is
stiffer than its KA reposing teacher's unchanged 2500/100/0 preset. The bundle is intended
to address flat-spawn peg sink-through at that preset. Its three values are selected
together; this does not isolate stiffness alone or qualify insertion behavior with the
committed convex parts. Teacher checkpoint hashes stay fixed across backends.
The RS post-training chains share that bundle, so the RS FMB vision student uses it
whichever of those chains supplies its teacher checkpoint.
Other teachers use the Newton preset's contact. The table gives the values. The vision students render
with Isaac RTX on Newton physics.
Every twin also states `env.sim.physics.collision_cfg.max_triangle_pairs`, the Newton narrow
phase's mesh-triangle pair capacity, which the preset leaves unset: the count grows with the
scene's mesh pairs and the env count, so each twin sizes it from its measured peak (its header
gives the measurement). A run that overflows it stops with the counts and this key, instead of
silently dropping mesh contacts.
A Newton run trained without this key ran at Newton's own 1,000,000; to replay or deploy it,
add the line `env.sim.physics.collision_cfg.max_triangle_pairs=1000000` to its `env_hydra_args.txt`.
Every twin needs the [Newton contact prerequisite](#newton-reposing-prerequisite) at runtime,
and the reposing twins spawn one object prototype per env, which clones slowly at 4096 envs on
stock Isaac Lab (the KA twin's header gives the measurement; the RS twins' startup is not yet
measured). A chain twin states the selector, its contact block and its capacity once, at job
level: both stages run on Newton.
See the [Newton FMB known issue](../../README.md#known-issues).

| Newton twin | PhysX twin | Contact block (ke / kd / `collision_decimation`) |
|---|---|---|
| `kuka_allegro_lift_teacher_newton` | `kuka_allegro_lift_teacher` | 2500 / 100 / 0 (preset) |
| `kuka_allegro_lift_distill_stereo_newton` | `kuka_allegro_lift_distill_stereo` | 2500 / 100 / 0 (its teacher's) |
| `rizon_sharpa_lift_teacher_newton` | `rizon_sharpa_lift_teacher` | 2500 / 100 / 0 (preset) |
| `rizon_sharpa_lift_distill_stereo_newton` | `rizon_sharpa_lift_distill_stereo` | 2500 / 100 / 0 (its teacher's) |
| `kuka_allegro_reposing_pretrain_pbt_newton` | `kuka_allegro_reposing_pretrain_pbt` | 2500 / 100 / 0 (preset) |
| `rizon_sharpa_reposing_pretrain_pbt_newton` | `rizon_sharpa_reposing_pretrain_pbt` | 40000 / 400 / 1 (0.005 s critically damped contact) |
| `kuka_allegro_insertion_posttrain_fmb_newton` | `kuka_allegro_insertion_posttrain_fmb` | 40000 / 400 / 1 (stiffer than its KA reposing teacher's preset) |
| `kuka_allegro_insertion_distill_posttrain_fmb_vision_newton` | `kuka_allegro_insertion_distill_posttrain_fmb_vision` | 40000 / 400 / 1 (its teacher's) |
| `rizon_sharpa_insertion_posttrain_fmb_newton` | `rizon_sharpa_insertion_posttrain_fmb` | 40000 / 400 / 1 (its RS reposing teacher's) |
| `rizon_sharpa_insertion_posttrain_bookshelf_shoe_newton` | `rizon_sharpa_insertion_posttrain_bookshelf_shoe` | 40000 / 400 / 1 (its RS reposing teacher's) |
| `rizon_sharpa_insertion_posttrain_lw_test_tube_newton` | `rizon_sharpa_insertion_posttrain_lw_test_tube` | 40000 / 400 / 1 (its RS reposing teacher's) |
| `rizon_sharpa_insertion_posttrain_motor_rotor_insertion_newton` | `rizon_sharpa_insertion_posttrain_motor_rotor_insertion` | 40000 / 400 / 1 (its RS reposing teacher's) |
| `rizon_sharpa_insertion_posttrain_plug_socket_newton` | `rizon_sharpa_insertion_posttrain_plug_socket` | 40000 / 400 / 1 (its RS reposing teacher's) |
| `rizon_sharpa_insertion_distill_posttrain_fmb_vision_newton` | `rizon_sharpa_insertion_distill_posttrain_fmb_vision` | 40000 / 400 / 1 (shared by the RS post-training chains) |

## Kit-free Newton rendering

Use the ordinary teacher or stereo recipe with `physics=newton_mjwarp` and
`renderer=newton_renderer` for Newton Warp without Kit, or `renderer=ovrtx`
for OVRTX. Environment defaults select compatible MJWarp capture, and Rizon's
Newton Warp visuals use an albedo atlas. Rizon fixed cameras use centered
projection with these experimental renderers; Isaac RTX retains measured
intrinsics. Wrist cameras still require Isaac RTX. Newton Warp has limited
lighting and PBR randomization compared with Isaac RTX.

## Dome light

A run has the rig's gray ground and its one dome light, shared by every env. A task whose cameras render RGB (the RGB students and
the clutter lift's two camera tasks) draws no ground on any renderer, so its cameras see the dome
light there too, and re-draws that light's HDR texture, turn and intensity at any env's
reset. An RTX renderer lights the scene with it. Newton's Warp renderer reads no
USD light: it shows the same draw behind the scene, where a camera's ray hits nothing, and
lights the scene with its own directional light, so the scene's shading does not follow the
draw.

`env.dome_light_per_env=true` gives each env of the clutter lift its own dome light, which
surrounds that env alone and is re-drawn at that env's reset. It needs `renderer=ovrtx`,
which keeps a dome light to its env, or `renderer=newton_renderer`, which shows each env's
own draw behind its scene; it is refused under Isaac RTX.

Under OVRTX each dome light holds its own copy of its HDR texture,
and its memory follows the texture's pixel count: with the pinned 4096x2048 textures that is
about 37 MiB of GPU memory per env (35 GiB at 624 envs and 46 GiB at 936, against 13 GiB at
624 with the shared light), and the renderer crashed loading 1,248 envs on a 96 GiB GPU. A
step takes about 4% longer than with the shared light. With the env's sphere light it is
two lights per env, and the build refuses 8,192 envs or more.

`env.dome_light_texture_width_px` draws the dome-light textures of the clutter lift's camera
tasks resampled down to that width, their aspect kept, so each env's own dome light fits the
recipe's env count. For the foveated task's 1,248 envs under OVRTX, against 18 GiB with the
shared light:

| Width | Per env | 1,248 envs |
|---|---|---|
| 1024 | 3 MiB | 22 GiB |
| 2048 | 12.5 MiB | 33 GiB |
| pinned (4096) | 37 MiB | crashed loading |

A step takes what it does with the shared light (252 to 269 ms against 267 ms). A
2048-wide texture has a pixel every 0.18 degrees and a 1024-wide one every 0.35; the lab
backdrop's panoramas, 1774 wide, have one every 0.2. The resampled textures are derived once
per machine from the pinned ones, into `$XDG_CACHE_HOME/dextrah/dome_light_textures`
(`~/.cache` when unset; 84 MB at 1024 wide), and none is uploaded. The width applies to the
shared light too, must be narrower than the pinned textures, and is refused with the lab
backdrop, which has no dome-light texture to draw.

Newton's Warp renderer holds each HDR texture once, whatever the env count, and each env
names the one it shows, so its memory follows the texture count: the 24 textures take
1.5 GiB as pinned and 0.1 GiB at 1024 wide. At 1,248 envs with a dome light per env a step
takes 84 ms and the GPU holds 9.0 GiB as pinned (86 ms and 7.6 GiB at 1024 wide), against
82 ms and 7.5 GiB with the dome light's draw off. Its intensity scales the texture so that
the background is as bright as OVRTX shows the same draw (within a quarter for most envs).

## Newton reposing recipes

### Newton reposing prerequisite

The program Newton recipes require a verified fix for
[Newton #4526](https://github.com/newton-physics/newton/issues/4526), which can cause
incorrect contact normals and objects passing through the table. A version label
alone does not establish that all affected shape pairs are fixed. Qualify the
selected dependency with controlled thin-object drops before training; no contact
patch is bundled with these recipes.

The stack installs from `deps.toml` by the top-level README's Installation; a cluster job's
`workspace-snapshot.yaml` records the image and every clone's commit. A cluster job runs Isaac
Lab's public image of that `deps.toml` stack, so qualify the stack itself.

### Newton reposing PBT

`kuka_allegro_reposing_pretrain_pbt_newton.yaml` defines an eight-policy
population and `rizon_sharpa_reposing_pretrain_pbt_newton.yaml` a 16-policy
one. The standard `--pbt` launcher submits one workflow per
policy; pool, GPU count and shared storage are launch arguments.
Use a qualified stack and a shared filesystem supporting cross-host `flock`.
Each new population needs its own shared root.

Policy `i` uses seed `base + i * num_gpus`; dex-rl then adds its GPU rank.
A trailing `--seed` sets the population base. Keep the recipe, base seed and GPU count unchanged when
resubmitting a selected policy with `--pbt_policy_idx`. Historical runs retain
their recorded images, seeds and configuration.

## Rendering prerequisites

Ordinary fresh environments on the supported Isaac Lab version do not require
dex-scale's stage-reuse patch. Constructor batching also applies to those runs.
Stage reuse and texture randomization with captured Newton camera rendering
require the native patch at `dex-scale/patches/isaaclab-stage-reuse.patch`.
Texture randomization logs its update path once at initialization: it uses the
renderer-owned API when available, otherwise preserves upstream Warp-array
updates for uncaptured rendering. The `newton_renderer` preset renders cameras
eagerly by default (`env.renderer_cfg.use_cuda_graph=false`), independently of
Newton physics capture (`env.sim.physics.use_cuda_graph`). Requesting camera
capture with stock texture-array replacement fails before texture updates.
