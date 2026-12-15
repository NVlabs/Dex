"""dextrah on the env-program engine: the COLD framework.

The program stack is three packages in two temperature layers (the hot-code-push
contract — see ``registry``):

- COLD framework (this package): node kinds (``bases``); asset handling
  (``object_library``, ``mesh_colliders`` — the Newton collider records of a mesh object
  and the committed-parts loader, ``table_frame``); the node and port names
  (``contract``), observation layouts (``obs_layout``), the typed task specs (``specs``),
  the reset-order checks (``checks``); the explicit deployment plan (``deploy``); the
  builder registry and swap plumbing (``registry``, ``snapshot``) — changes here
  are a worker relaunch.
- COLD node library (``dextrah.nodes``): the concrete nodes the tasks compose; it
  imports this package and never ``dextrah.tasks``.
- HOT task layer (``dextrah.tasks``): the task node library, the task builders and
  their shared parts — snapshot-reloadable onto live workers; crossed only by name
  through the registry.
  ``docs/file_guide_for_new_system.txt`` carries the same listing.
"""
