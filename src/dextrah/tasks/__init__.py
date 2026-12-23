"""The HOT zone: task builders + the task node library.

Everything under ``dextrah.tasks`` is the hot-code-push
prefix — the code an agent-as-trainer may edit and push onto running
workers as one whole-subtree versioned snapshot (``dexhot_<commithash>``).
``dextrah.program`` (bases, registry, deploy) and ``dextrah.nodes``
(scene/fabric/kinematics nodes) are the COLD layer.

Rules (see ``dextrah.program.registry`` and tests/test_hot_cold_contract.py):

- hot imports cold freely, by ABSOLUTE name
  (``from dextrah.program.bases import ...``) — a snapshot is
  imported as ``dexhot_<hash>.task``, where a parent-relative import
  would resolve to ``dexhot_<hash>.bases``, which doesn't exist;
- cold never imports this package — builders cross by NAME through the
  registry at graph-build time;
- intra-subtree imports stay RELATIVE (``from .nodes import ...``) so a
  snapshot resolves within itself — and never reach ABOVE this package
  (no ``..``);
- no module-level state that outlives a graph, no monkeypatching: hot
  contributions enter via the registry and die with the graph;
- swap continuity (engine-unenforceable convention): any node whose
  ``reset()`` writes sim/world state MUST implement ``adopt()`` (seed
  owned buffers by READING the live world, never writing it) — the
  ``setup(seed='adopt')`` gate only catches the ``bind_scene`` set, and
  sim-writers without scene handles exist (gravity pushes, material
  mutations); nodes with carryable logical state (curricula, ladders,
  metrics) SHOULD implement ``get_state()``/``set_state()`` so
  ``env_state='carry'`` swaps keep them.

A task program is one module named for its task, holding the teacher and
its students (``lift``, ``insertion``, ``cspace_reposing``, ``droid_lift``). The programs ``lift``,
``insertion``, ``cspace_reposing`` and ``droid_lift`` compose named, constructor-ordered node groups, the
shared parts: a part is a plain class constructed inside a program's
``with engine.build(...)`` block whose ``__init__`` registers one node
group with ``self.<name> = Cfg(...).make(...)`` (every attribute name is a
``contract.NODE`` constant), takes its upstream parts as constructor
arguments (registration order, which is reset order, is right by
construction) and reads nothing off the env cfg: ``Curriculum`` → the
program's own scene on ``RobotRig`` (``robot_rig``) → ``RobotSensing`` →
``ActionFabric`` → ``SuccessChain`` on a ``TableWorkspace``
(``table_workspace``) (+ ``GripperLiftRewards`` for a parallel gripper's lift,
``gripper_lift_rewards``; + ``Vision`` and the ``student_parts`` mixins for the
students); ``deploy_plan`` registers no nodes — ``standard_robot_plan(task)``
returns the standard robot's deployment plan.

Importing this package registers the builders (lift, lift_distill,
insertion, cspace_reposing and their students) as a side effect — that is
the boot path; a snapshot load re-registers the same names from the
snapshot modules. The Droid lift's builders, droid_lift and droid_lift_distill,
register the same way, and so do the clutter lift's, clutter_lift, foveated_clutter_lift and
fixed_camera_clutter_lift, and the two camera tasks' with touch.
"""

from . import insertion as _insertion  # noqa: F401  (insertion and its students)
from . import lift as _lift  # noqa: F401  (registers lift and its students)
from . import cspace_reposing as _cspace_reposing  # noqa: F401  (cspace_reposing, its students)
from . import droid_lift as _droid_lift  # noqa: F401  (registers droid_lift and its student)
from . import clutter_lift as _clutter_lift  # noqa: F401  (registers clutter_lift)
from . import foveated_clutter_lift as _foveated_clutter_lift  # noqa: F401  (its foveated task)
from . import fixed_camera_clutter_lift as _fixed_camera_clutter_lift  # noqa: F401  (its fixed-camera task)
