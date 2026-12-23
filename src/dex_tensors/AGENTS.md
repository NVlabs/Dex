# AGENTS.md — dex_tensors

Guidance for the `dex_tensors` package (`src/dex_tensors`, tests in `tests/dex_tensors`). The
repo's root `AGENTS.md` applies here too; this file adds the engine's architecture and
conventions and must not contradict it.

## Overview

Dex-tensors is a compute graph framework for robotics. Nodes form a DAG of tensor computations that runs identically in training and deployment. The graph is the deployable artifact — the same node code runs in Isaac Lab simulation and on the real robot.

## The engine

`engine/` is the authoring and execution API: node kinds `Node`, `IdempotentStatefulNode` and
`ProgressiveStatefulNode`, inputs as constructor kwargs, `OutTensor()` outputs and owned state,
`Feedback()` for a read of a node defined later and a `Tick()` clock; `engine.build(...)` collects
the nodes and `g.program(...)` binds the finalized graph to named entry points (`Program`). Its
module docstrings are its reference: `engine/__init__.py` (public surface), `engine/_node.py`
(node kinds, authoring), `engine/_graph.py` (the execution rules), `engine/_capture.py` (CUDA-graph
capture of a deploy-process tick).

### The graph defines deployment

A deploy build (`DeployBuild`) constructs a process's member nodes for real and every other node
inert, so the process's subgraph wires exactly as the full training build; its cut inputs are
supplied by `pin()`. Cross-process edges are transport (ZMQ, SHM), and the computational sequence
must match the single-process behavior.

### A stand-in serves a deployable chain in training

`engine.stand_in(serves=..., shape=..., dtype=...)` is the one exception to "the same nodes run in
training and deployment". The scope's nodes form a chain and name one stateless `substitute()`
output. A training build registers them unconstructed, with their wiring, and resolves the
substitute as the served output made before the scope, checked against the scope's per-env shape and
dtype; a raw `buffer()` read of the substitute is the served buffer, and its `pin()`, `touch()` and
`unpin()` invalidate the served output's readers. A deploy build constructs the scope's members as
any build does, and the served node is never a member. `Graph.reads` keeps the wiring as written
(the deployment view); `Graph.stand_ins()` lists the scopes. The engine checks structural constraints
(one substitution, per-env shape and dtype, a stateless substitute, no nesting), not agreement
between the substitute's value and the served output. Whoever opens a scope must supply a parity
test comparing the two on the same inputs with a stated tolerance. The rule is the scope, its one
substitution, its schema and that introspection, and nothing more.

### The engine stays generic

The root `AGENTS.md` design rule, word for word (`tests/test_design_rules.py`):

- **Generic libraries stay generic.** Generic libraries (`dex_tensors`) carry no consumer or training-methodology fact; a library's pins live in it.

For the engine, task roles, distillation slices and task codes are consumer facts: a consumer's
need goes in the consumer or a general extension point, and a pin the engine needs lives here,
never restated by a consumer.

## Transport

`network_transport.NetworkTensorBuffer` carries one tensor or a dict of tensors between processes
over ZeroMQ: every caller states whether its end binds (`bind=`) and the other end connects. A
producer that binds fans out over PUB/SUB; a consumer that binds hears its one producer over
PUSH/PULL, because a bound conflated SUB can lose its subscription and never deliver. A
conflated consumer always reads the newest message (missed messages are dropped, never
queued); conflation is per connected producer, so a bound consumer has one. A consumer
refuses a message whose kind, shape or dtype differs from its declaration, or a dict that
lacks a declared entry; an entry only some producers send is left undeclared and arrives on
top. A producer publishes exactly its declared entries.
The raw `serialize_tensor` message over `ZeroMQPubSender`/`ZeroMQSubReceiver` carries a tensor
whose shape only its producer knows.

## Common Commands

```bash
# Run tests
python -m pytest tests/dex_tensors -x -q

# Run a specific test
python -m pytest tests/dex_tensors/test_engine.py -x -v
```

## File Structure

```
src/dex_tensors/
  __init__.py              — package marker (no exports)
  network_transport.py     — NetworkTensorBuffer (ZeroMQ PUB/SUB transport)
  engine/                  — the engine
    _graph.py              — the graph: capture, wiring, finalize checks, execution
    _node.py               — node kinds and local-member authoring
    _program.py            — Program: a finalized graph bound to named entry points
    _capture.py            — CUDA-graph capture of a deploy-process tick
    _cfgcheck.py           — construction-time validation of a NodeCfg's fields
    _context.py            — the graph being built (ambient build context)
    _core.py               — core value types and errors
```
