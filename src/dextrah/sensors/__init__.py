"""Sensor code outside the program packages: the program env (``dextrah/{program,nodes,tasks}/``)
and the deployment side import from here, and nothing here imports the program packages.

- ``camera`` — camera calibration helpers (intrinsics resize/resolve, the RTX lens author)
  and the mounted camera's names and pose composition;
- ``camera_params`` — the frozen camera records: what a robot's fixed camera and a
  link-mounted camera are, built from the robot's calibration;
- ``mounted_camera`` — the Isaac Lab camera sensor re-posed in its parent link's frame;
- ``contact`` — contact sensor body-pattern expansion;
- ``newton_camera``, ``rtx_camera`` — the per-renderer fisheye adapters of the camera model.
"""
