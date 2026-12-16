"""Documentation release checks run with stdlib and PyYAML only, without the simulator."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/docs"))

from build_site import (
    MANUAL,
    MEDIA,
    cli_help,
    launcher_parsers,
    repository_provider,
    repository_url,
    rewrite_links,
    site_config,
    site_urls,
    source_url,
    verify_media,
)
from check_examples import check_launcher_command
from check_links import check_links

INTERNAL = site_config()
REPOSITORY_URL = INTERNAL["repository"]["url"]
COMPANION_VARIABLES = [site["env"] for site in INTERNAL["sites"].values()]


class DocumentationBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(os.environ))
        for variable in ["DOCS_REPOSITORY_URL", "DOCS_REPOSITORY_PROVIDER", *COMPANION_VARIABLES]:
            os.environ.pop(variable, None)

    def test_source_links_follow_this_repositories_revision(self) -> None:
        content = "[launcher](../../src/dextrah/deployment/launch.py) [next](quickstart.md)"
        actual = rewrite_links(content, MANUAL / "index.md", "release/test")
        self.assertIn(
            f"{REPOSITORY_URL}/blob/release%2Ftest/src/dextrah/deployment/launch.py", actual
        )
        self.assertIn("[next](quickstart.md)", actual)

    def test_github_source_links_keep_revision_query_and_anchor(self) -> None:
        with patch.dict(
            os.environ,
            {
                "DOCS_REPOSITORY_URL": "https://github.com/example/dex/",
                "DOCS_REPOSITORY_PROVIDER": "github",
            },
        ):
            actual = rewrite_links(
                "[source](../../src/dextrah/deployment/launch.py?plain=1#L12) [local](quickstart.md)",
                MANUAL / "index.md",
                "release/v1",
            )
            self.assertIn(
                "https://github.com/example/dex/blob/release%2Fv1/src/dextrah/deployment/launch.py"
                "?plain=1#L12",
                actual,
            )
            self.assertIn("[local](quickstart.md)", actual)
            self.assertEqual(repository_provider(), "github")
            self.assertEqual(repository_url(), "https://github.com/example/dex")

    def test_repository_routes_support_subpaths_and_reject_invalid_settings(self) -> None:
        self.assertEqual(repository_url(), REPOSITORY_URL)
        self.assertEqual(repository_provider(), "github")
        with patch.dict(os.environ, {"DOCS_REPOSITORY_URL": "https://source.example/team/dex/"}):
            self.assertEqual(
                source_url("docs/a file.md", "v1"),
                "https://source.example/team/dex/blob/v1/docs/a%20file.md",
            )
        for invalid in (
            "/relative",
            "file:///tmp/repo",
            "https://source.example/repo?q=1",
            "https://source.example/repo#readme",
        ):
            with (
                self.subTest(url=invalid),
                patch.dict(os.environ, {"DOCS_REPOSITORY_URL": invalid}),
            ):
                with self.assertRaisesRegex(ValueError, "DOCS_REPOSITORY_URL"):
                    repository_url()
        with patch.dict(os.environ, {"DOCS_REPOSITORY_PROVIDER": "other"}):
            with self.assertRaisesRegex(ValueError, "DOCS_REPOSITORY_PROVIDER"):
                repository_provider()

    def test_github_cta_changes_in_html_but_code_samples_remain_literal(self) -> None:
        cta = f'<a href="{REPOSITORY_URL}">Browse source</a>'
        content = f"```{{raw}} html\n{cta}\n```\n```html\n{cta}\n```\n```{{code-block}} html\n{cta}\n```\n"
        with patch.dict(
            os.environ,
            {
                "DOCS_REPOSITORY_URL": "https://github.com/example/dex",
                "DOCS_REPOSITORY_PROVIDER": "github",
            },
        ):
            actual = rewrite_links(content, MANUAL / "index.md", "v1")
        self.assertIn('```{raw} html\n<a href="https://github.com/example/dex">', actual)
        self.assertIn(f"```html\n{cta}\n```", actual)
        self.assertIn(f"```{{code-block}} html\n{cta}\n```", actual)

    def test_repository_root_link_names_the_build_repository_without_its_host(self) -> None:
        content = (
            '```{raw} html\n<a href="../../">Browse source</a> <a href="quickstart/">Start</a>\n'
            '<a href="_static/media/clip.mp4">Clip</a> <a href="#gallery">Gallery</a>\n```\n'
            "[code](../../)\n"
        )
        actual = rewrite_links(content, MANUAL / "index.md", "v1")
        self.assertIn(f'<a href="{REPOSITORY_URL}">Browse source</a>', actual)
        self.assertIn(f"[code]({REPOSITORY_URL})", actual)
        for literal in ('href="quickstart/"', 'href="_static/media/clip.mp4"', 'href="#gallery"'):
            self.assertIn(literal, actual)
        with patch.dict(os.environ, {"DOCS_REPOSITORY_URL": "https://github.com/example/dex"}):
            actual = rewrite_links(content, MANUAL / "index.md", "v1")
        self.assertIn('<a href="https://github.com/example/dex">Browse source</a>', actual)
        self.assertIn("[code](https://github.com/example/dex)", actual)

    def test_raw_html_hrefs_on_a_nested_page_stay_page_relative(self) -> None:
        content = (
            '```{raw} html\n<a href="../_static/media/clip.mp4">Clip</a> <a href="../quickstart/">Start</a>\n'
            '<a href="../../pyproject.toml">Project</a> <a href="../../">Browse source</a>\n```\n'
        )
        actual = rewrite_links(content, MANUAL / "tutorial-adept.md", "v1")
        for literal in (
            'href="../_static/media/clip.mp4"',
            'href="../quickstart/"',
            'href="../../pyproject.toml"',
        ):
            self.assertIn(literal, actual)
        self.assertIn(f'<a href="{REPOSITORY_URL}">Browse source</a>', actual)

    def test_missing_source_link_fails_before_release(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing repository link"):
            rewrite_links("[missing](../../src/dextrah/removed.py)", MANUAL / "index.md", "test")

    def test_companion_base_url_supports_subpath_deployment(self) -> None:
        sites = {name: "https://docs.example/site/" for name in COMPANION_VARIABLES}
        with patch.dict(
            os.environ, sites | {"DEX_SCALE_DOCS_URL": "https://docs.example/team/scale"}
        ):
            self.assertEqual(site_urls()["dex-scale"], "https://docs.example/team/scale/")
        with patch.dict(os.environ, sites | {"DEX_RL_DOCS_URL": "/relative/"}):
            with self.assertRaisesRegex(ValueError, "DEX_RL_DOCS_URL"):
                site_urls()

    def test_every_companion_website_is_required(self) -> None:
        for missing in COMPANION_VARIABLES:
            others = {name: "https://docs.example/site/" for name in COMPANION_VARIABLES}
            del others[missing]
            with self.subTest(missing=missing), patch.dict(os.environ, others, clear=True):
                with self.assertRaisesRegex(ValueError, missing):
                    site_urls()

    def test_code_is_literal_and_links_after_directives_are_rewritten(self) -> None:
        text = "```bash\n[example](../../not-a-file)\n```\n```{note}\nNote.\n```\n[code](../../pyproject.toml)"
        actual = rewrite_links(text, MANUAL / "index.md", "test")
        self.assertIn("[example](../../not-a-file)", actual)
        self.assertIn(f"{REPOSITORY_URL}/blob/test/pyproject.toml", actual)

    def test_launcher_references_come_from_current_source_without_the_simulator(self) -> None:
        loaded_before = set(sys.modules)
        help_text = cli_help()
        self.assertIn("--recipe_yaml", help_text["launch-help.txt"])
        self.assertIn("--print-plan", help_text["deploy-help.txt"])
        for heavy in ("torch", "isaaclab", "fabrics_sim"):
            self.assertNotIn(heavy, set(sys.modules) - loaded_before)

    def test_example_check_refuses_unknown_flags_and_missing_files(self) -> None:
        parsers = launcher_parsers()
        page = MANUAL / "index.md"
        recipe = "configs/train/does_not_exist.yaml"
        with self.assertRaisesRegex(ValueError, "missing file"):
            check_launcher_command(
                page,
                "dextrah.training.launch",
                [
                    "python",
                    "-m",
                    "dextrah.training.launch",
                    "--recipe_yaml",
                    recipe,
                    "--num_gpus",
                    "1",
                ],
                parsers,
                {},
            )
        with self.assertRaisesRegex(ValueError, "refuses"):
            check_launcher_command(
                page,
                "dextrah.deployment.launch",
                [
                    "python",
                    "-m",
                    "dextrah.deployment.launch",
                    "--config",
                    "x.yaml",
                    "--no-such-flag",
                ],
                parsers,
                {},
            )

    def test_example_check_follows_a_config_the_page_copies(self) -> None:
        parsers = launcher_parsers()
        copy = "configs/local/docs-check-copy.yaml"
        command = ["python", "-m", "dextrah.deployment.launch", "--config", copy, "--print-plan"]
        copies = {os.path.abspath(copy): "configs/deploy/program_ka_sim.yaml"}
        check_launcher_command(
            MANUAL / "index.md", "dextrah.deployment.launch", command, parsers, copies
        )
        with self.assertRaisesRegex(ValueError, "missing file"):
            check_launcher_command(
                MANUAL / "index.md", "dextrah.deployment.launch", command, parsers, {}
            )

    def test_media_is_hydrated_and_matches_provenance(self) -> None:
        verify_media(MEDIA)

    def test_altered_or_unrecorded_media_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            media = Path(directory)
            (media / "clip.mp4").write_bytes(b"clip")
            asset = {"file": "clip.mp4", "sha256": hashlib.sha256(b"clip").hexdigest(), "bytes": 4}
            (media / "provenance.json").write_text(json.dumps({"assets": [asset]}))
            verify_media(media)
            (media / "other.mp4").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "without a provenance record.*other.mp4"):
                verify_media(media)
            (media / "other.mp4").unlink()
            (media / "clip.mp4").write_bytes(b"edit")
            with self.assertRaisesRegex(ValueError, "differs from its recorded provenance"):
                verify_media(media)

    def test_link_checker_accepts_relative_subpaths_and_rejects_broken_anchors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory)
            (site / "guide").mkdir()
            (site / "index.html").write_text('<a href="guide/#install">Guide</a>')
            guide = site / "guide/index.html"
            guide.write_text('<h1 id="install">Install</h1><a href="../">Home</a>')
            self.assertEqual(check_links(site), 2)
            guide.write_text('<h1 id="renamed">Install</h1>')
            with self.assertRaisesRegex(ValueError, "missing anchor"):
                check_links(site)


if __name__ == "__main__":
    unittest.main()
