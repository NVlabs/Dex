"""The scene layer: standalone Isaac Lab source nodes, one leaf per source family.

Each source owns one piece of the scene end to end — ``setup_scene()``
authors the USD prims / IsaacLab assets (``clone_groups()`` feeds the IL3
ClonePlan; ``post_clone_setup`` picks the side of the clone), the first
``reset()`` resolves sim views and allocates the owned buffers, later
resets re-randomize and reseed sim state, and ``refresh()`` re-reads the
sim into the owned tensors.

Engine semantics:

- Sources are ``IdempotentStatefulNode``s: ``refresh()`` runs lazily off
  ``refresh_on=sim_tick.tick``.
- Sim-write methods live on the owners: ``articulation.set_joint_targets``
  and ``obj.apply_wrench`` — hooks stay sim-agnostic.
- ``ArticulationSourceNode.reset`` publishes the current sim reading for
  every env, then seeds the reset rows (spawn pose; force channels zeroed,
  so the first post-reset obs carries no end-of-episode forces).
- Simulator dependencies: a source that reads or writes the simulator calls
  those operations through ONE constructor dependency, ``sim_io`` — a
  ``Protocol`` per node (``ArticulationSim``, ``MeshObjectSim``, ``TableSim``,
  ``ADRStepperSim``, ``CameraSim``) whose default is the node's own Isaac Lab method
  (``resolve_sim_io``). Replay tests inject playbacks there; a
  dependency is setup data, never cfg, and never reorders a stage.
- ``ADRStepperNode``: HELD — state moves
  only in reset(). The stepper's success input is a Feedback onto
  SuccessMetricNode's OWNED state (the end-of-episode success rate, held
  across the reset pass) - the ordinary feedback => owned rule.

Leaves: ``articulation``, ``primitive_object``, ``mesh_object``, ``catalog_fixture``,
``camera``, ``table``, ``world`` (ground plane, lighting), ``visual_randomization``,
``adr_stepper`` and ``contact_sensor`` hold one source family each; ``object_geometry``
holds the object cfg checks and local geometry the object sources share, ``sim_io`` the
simulator access and USD authoring every source shares, and ``cloning`` the clone planning
the sources and the env share.

Isaac Lab-dependent bodies are validated at the training smokes; the pure
helpers (camera geometry/naming) are unit-tested CPU-side.
"""
