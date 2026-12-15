"""Deployment reads the student flag from the run's algorithm (``dagger``)."""

from dataclasses import replace

import yaml

from dextrah.deployment.artifacts import ResolvedArtifacts, is_distillation_run

CSPACE_STUDENT = "Dextrah-KukaAllegro-Cspace-FMB-BC-Program"


def _resolved(tmp_path, mode, agent_cfg):
    path = tmp_path / "dex_rl_exp.yaml"
    path.write_text(yaml.safe_dump(agent_cfg))
    return ResolvedArtifacts(
        mode=mode,
        checkpoint="/run/ckpt.pth",
        checkpoint_metadata=None,
        deployment_plan=None,
        env_hydra_args=[],
        task=CSPACE_STUDENT,
        agent_cfg_path=str(path),
        save_dir=str(tmp_path),
    )


def test_student_flag_follows_the_algorithm(tmp_path):
    dr = _resolved(tmp_path, "dagger", {"algorithm": "dagger", "task": "T"})
    assert is_distillation_run(dr) is True
    assert is_distillation_run(replace(dr, mode="ppo")) is False
