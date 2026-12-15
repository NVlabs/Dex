"""Typed task spec types for the program-env stack: data the program families consume.

``insertion`` holds the single-relation insertion spec types, the pure derivations on them
(the seat in the env frame, the scene-spawn ADR table, the mesh-library location of an object
USD) and the FMB kit both robot cells use; ``reposing`` holds the reposing spec types, the
teacher record and the values and curriculum parts both cells share. The task instances live
in each task's ``spec.py`` under ``dextrah.envs``. ``gripper_lift`` holds the grasp spec the
Droid lift cfg builds from its knob record. No robot package and no Isaac Lab is
imported here: the specs are plain frozen dataclasses a test, a cfg or a builder reads on CPU.
"""

# Lift observations saturate mesh-surface distances beyond this query radius, in metres.
LIFT_MESH_DISTANCE_MAX_M = 2.0
