"""The required-value marker (``???``) in training configs and recipes.

A yaml value of ``???`` (OmegaConf's mandatory-value convention) declares a key that must
be provided at launch: an override for an agent-config key, a flag value for an argparse
key. Declarations live in the agent yaml that owns the key (e.g. the PBT cfg's
``pbt.policy_idx``); a ``???`` recipe value behaves identically. ``scripts/rl/train.py``
(``stage_source.refuse_required_markers``) refuses a flag or override still at the marker
before the app launches, and dex-rl
refuses an agent-config key still at it when it resolves the config.
"""

REQUIRED_MARKER = "???"
