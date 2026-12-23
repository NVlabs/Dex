# Add a sensor

With a task and a robot of your own ([Add a task](tutorial-task.md),
[Add a robot](tutorial-robot.md)), what is left is what the task senses.

A sensor in Dex is a source node: it reads the simulator and publishes tensors
that other nodes and the observation layouts consume. The shipped sources are
the cameras of a cell's rig ([`camera_rig.py`](../../src/dextrah/nodes/camera_rig.py):
stereo, wrist and fisheye RGB, and depth), the contact sensors
([`contact.py`](../../src/dextrah/nodes/contact.py)) and the Sharpa TacMap
tactile maps ([`tactile.py`](../../src/dextrah/nodes/tactile.py)). This page
follows the TacMap source from the simulator to a student's observation and its
deployment.

## 1. Put the simulator read behind a protocol

The node never calls the simulator directly. It names what it needs from the
simulator as a protocol, and a table maps each physics backend to an
implementation:

```python
class TactileSim(Protocol):
    def read_sim(self, node: SharpaTactileSourceNode) -> None: ...

TACTILE_SIMS = {PhysicsBackend.PHYSX: IsaacTacmapSensor}
```

The node resolves its implementation at construction with
`resolve_sim_io(type(self).__name__, sim_io, TactileSim, TACTILE_SIMS, env)`
([`sim_io.py`](../../src/dextrah/nodes/scene/sim_io.py)). A backend missing
from the table is refused when the program is built, naming the node: the TacMap
sensor is a PhysX ray caster, so a tactile task on Newton fails before it runs.
Tests pass their own `sim_io`, so the node's contract runs without a simulator.

## 2. Write the node and its configuration

`SharpaTactileSourceNode` is an `IdempotentPrivilegedNode`
([`bases.py`](../../src/dextrah/program/bases.py)): idempotent, stateful and
training-only, because it reads the Isaac Lab environment
(`requires_env = True`). Its inputs are constructor arguments, the outputs of
other nodes (here the object's root pose), so the wiring is fixed when the
graph is built. Its outputs are attributes with documented shapes, such as
`sharpa_tactile_deform_raw` (N, F, H, W) uint8.

Its configuration, `SharpaTactileSourceNodeCfg`, has no defaults: every field
is required and `__post_init__` refuses an inconsistent value by name (a finger
without a map, a non-positive stride). `reset(env_ids)` publishes the current
reading and zeros the reset environments; `refresh()` reads again.

## 3. Wire it into a task part

A task part builds the node from the cell, so the robot's facts have one
source. `TactileStudent`
([`student_parts.py`](../../src/dextrah/tasks/student_parts.py)) makes the
source from the active hand's `TactileRigCfg`, adds the per-finger anchors from
forward kinematics and a preprocessing node, and returns the channels a layout
may name:

```python
self.sharpa_tactile = SharpaTactileSourceNodeCfg(...).make(
    env,
    object_root_pos=self.obj.object_root_pos,
    object_root_quat=self.obj.object_root_quat,
)
self.tactile_preproc = TactilePreprocNodeCfg(...).make(deform_raw=self.tactile_deform_raw)
```

The node's graph name, `sharpa_tactile`, is listed in `PROGRAM_NODES` in the
program contract ([`contract.py`](../../src/dextrah/program/contract.py)),
and the student's observation layout names `sharpa_tactile_deform` like any
other channel. A cell with no tactile rig is refused by name.

## 4. Decide how it deploys

A privileged source does not run on the robot. A student that reads the sensor
and deploys takes the sensor's raw stream as a cut input of its policy process,
and the preprocessing (the TacMap blur) runs inside the policy, so the robot's
stream goes through the same code as training. The plan also records the
sensor's facts (`tactile_record`: finger order, the driver's finger order,
anchors, blur), which the launcher holds against the cell before anything starts.

A sensor with no robot-side stream stays training-only: the depth student
declares `NO_DEPLOY`, and teachers read contact forces as privileged
observations. [Add a task](tutorial-task.md) covers the rest of a task, and
[Zero-code deployment](tutorial-deploy.md) shows a plan in use.

That completes making Dex your own. Next: the methods from the papers, starting
with [ADEPT: pre-train, post-train, distill](tutorial-adept.md).
