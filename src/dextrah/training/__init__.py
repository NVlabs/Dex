"""Dextrah training infrastructure for the dex-rl backend.

The entry points are ``scripts/rl/train.py`` and ``play.py``; ``launch.py`` runs a
recipe locally or on OSMO. ``video/`` holds the evaluation-video recorders, ``pbt/`` the
population-based training, and the ``dex_rl_*`` modules the env resolution and run
artifacts the entry points share.

A ``dex_rl`` in a name means the dex-rl library itself: its API (``dex_rl_exp.yaml``, the
``dex_rl_*entry_point_cfg`` gym keys, ``logs/dex_rl``), dextrah's adapters to it (the
``dex_rl_*`` modules, ``DexRLPolicyDriver``) and its agent configs (``dex_rl_*_cfg.yaml``,
named by framework as Isaac Lab's agent configs are).
"""
