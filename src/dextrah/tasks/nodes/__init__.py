"""Shared task nodes, grouped by domain.

Inputs are constructor kwargs (wired at the call site), outputs are
``OutTensor()`` attributes, behavior stays in the cfg.

Single-arm (KA). Dual-arm paths (lateral OOB checks, wrong-hand
zeroing, cross-wired per-arm rewards) are intentionally absent.
"""
