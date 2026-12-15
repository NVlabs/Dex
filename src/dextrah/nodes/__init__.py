"""The COLD node library of the env-program stack.

Each module holds one family of concrete nodes with their cfgs, on the kinds in
``dextrah.program.bases``: the scene sources and asset handling (``scene``, a package
with one leaf per source family, ``mesh_distance``, ``kinematics``, ``fabric``); ``camera_rig`` — the
env cfgs' camera rigs, which name the robot cell's cameras (the rotation and pose
helpers live in ``dextrah.geometry.transforms``, the camera records in ``dextrah.sensors``);
``goal`` — goal owners for the insertion task; ``keypoint`` — object-geometry
observations: keypoints, pointclouds, the 6-D rotation, pose packing, the grasp frame;
``fixture`` — insertion scene sources: the kinematic fixture and the peg/board spawn
offsets; ``reposing`` — nodes only the reposing family needs: the resampling goal
owner, gravity curriculum, contact-gated reward terms and its action mapping;
``contact`` — contact sensing: the sensor source, contact observations and penalties;
``tactile`` — Sharpa TacMap tactile sensing, wired by the RS FMB and peg-lift
visuotactile students: the sensor source, per-finger anchors and the byte-map
preprocessing; ``delay`` — the training-side observation delay, a frame ring per camera
timing group or TacMap block with a nonzero range; ``gripper`` — the parallel
gripper's action mapping, contacts, rewards and penalties.

The library imports ``dextrah.program`` and never ``dextrah.tasks``; changes here are a
worker relaunch.
"""
