"""Exercise actual 24-policy selection for the diagnostic staging order."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from tests.test_pbt_population import RolloutInfo, StopAction, _observer, _pbt_config


def test_pbt24_selects_top_eight_donor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path
    with monkeypatch.context() as patch:
        for policy in [*range(1, 24), 0]:
            cfg = replace(
                _pbt_config(root),
                policy_idx=policy,
                num_policies=24,
                replace_fraction=1 / 3,
                mutation_rate=1.0,
            )
            observer, _, _, _ = _observer(patch, root, config=cfg)
            observer.start("unused")
            try:
                score = float(policy) if policy else 0.001
                result = observer.after_rollout(
                    RolloutInfo(
                        update=0,
                        training_env_steps=4,
                        completed_episode_count=2,
                        completed_episode_extras={"true_objective": [score, score]},
                    )
                )
                if policy:
                    assert result.action == StopAction.CONTINUE, (policy, result)
                else:
                    assert result.action == StopAction.STOP_WITHOUT_SAVE
                    request = yaml.safe_load((root / "restart.yaml").read_text())
                    assert request["pbt_state"]["parent_policy_idx"] in range(16, 24), request
                    assert request["pbt_state"]["restart_serial"] == 1
            finally:
                observer.close()
