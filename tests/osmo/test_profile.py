"""dextrah.osmo.profile: a site profile names every site value; none has a default."""

from pathlib import Path

import pytest

from dextrah.osmo import SubmitError
from dextrah.osmo.profile import load_profile

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE = """
pool = "pool-a"
priority = "LOW"
wandb_entity = "team"

[resources]
cpu = 8
memory = "64Gi"
storage = "100Gi"

[credentials.wandb]
name = "wandb-auth"
key = "wandb_pass"
"""
GIT = """
[credentials.git]
name = "pat"
key = "token"
host = "git.example:8443"
"""


def write(tmp_path, text):
    path = tmp_path / "site.toml"
    path.write_text(text)
    return path


def test_a_profile_without_a_git_credential_clones_public_repos_only(tmp_path):
    profile = load_profile(write(tmp_path, PROFILE))
    assert (profile.pool, profile.priority, profile.wandb_entity) == ("pool-a", "LOW", "team")
    assert (profile.cpu, profile.memory, profile.storage) == (8, "64Gi", "100Gi")
    assert (profile.wandb.name, profile.wandb.key) == ("wandb-auth", "wandb_pass")
    assert profile.git is None


def test_a_git_credential_names_its_host(tmp_path):
    profile = load_profile(write(tmp_path, PROFILE + GIT))
    assert (profile.git.name, profile.git.key, profile.git.host) == (
        "pat",
        "token",
        "git.example:8443",
    )


@pytest.mark.parametrize(
    "old, new, message",
    [
        ('pool = "pool-a"\n', "", "has no pool"),
        ("cpu = 8\n", "", "has no resources.cpu"),
        ('key = "wandb_pass"\n', "", "has no credentials.wandb.key"),
        (
            'priority = "LOW"\n',
            'priority = "LOW"\nregion = "x"\n',
            r"unknown site profile keys \['region'\]",
        ),
        ('host = "git.example:8443"', 'host = "https://git.example"', "must be a host name"),
        ("cpu = 8\n", 'cpu = "8"\n', "resources.cpu must be a positive integer"),
        ("[credentials.git]", "[credentials.gitlab]", r"unknown keys \['gitlab'\] in credentials"),
        (
            'storage = "100Gi"\n',
            'storage = "100Gi"\nbogus = 1\n',
            r"unknown keys \['bogus'\] in resources",
        ),
        (
            'host = "git.example:8443"',
            'host = "git.example:8443"\nzzz = 1',
            r"unknown keys \['zzz'\]",
        ),
        ('memory = "64Gi"\n', "memory = 64\n", "resources.memory must be a non-empty string"),
        ('pool = "pool-a"\n', 'pool = ""\n', "pool must be a non-empty string"),
    ],
)
def test_a_missing_unknown_or_malformed_value_is_refused(tmp_path, old, new, message):
    text = PROFILE + GIT
    assert text.count(old) == 1
    with pytest.raises(SubmitError, match=message):
        load_profile(write(tmp_path, text.replace(old, new)))


def test_the_dex_site_profile_loads():
    profile = load_profile(REPO_ROOT / "configs" / "osmo" / "dex.toml")
    assert profile.git is None
