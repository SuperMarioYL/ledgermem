"""Single-source-of-truth version-consistency test.

Regression for the v0.8.0 fix-site-content-version-drift: the marketing site's
``web/site.json`` ``content_version`` shipped ``v0.6.0`` on the v0.7.0 tag
while every other version surface read ``0.7.0`` — the site was never refreshed
across two minor bumps (its ``generated_at`` predated the v0.6.0 ship date), so
the one visitor-facing version stamp drifted a minor behind the shipped tag.

This test pins ALL version surfaces to one value so the drift cannot recur
silently. It FAILS on the shipped v0.7.0 tag (site read v0.6.0) and PASSES after
the v0.8.0 bump. Surfaces asserted, in lockstep:

* ``VERSION`` file (repo root)
* ``ledgermem.__version__``
* ``pyproject.toml`` ``[project] version``
* ``ledgermem --version`` CLI output (rendered by ``click.version_option``)
* ``web/site.json`` top-level ``content_version`` (``v`` prefix stripped)
* ``web/site.json`` ``meta.content_version`` (the second site version field,
  added v0.10.0 after a stale value there left the suite green)
* ``web/site.json`` ``footer.tag`` leading version
* ``README.md`` / ``README.en.md`` release banner version
* ``docs/demo-results.json`` ``version`` (recorded demo provenance)
* ``CHANGELOG.md`` head release entry
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from click.testing import CliRunner

from ledgermem import __version__
from ledgermem.cli import cli

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED = "0.10.0"


def _version_file() -> str:
    return (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _pyproject_version() -> str:
    with (REPO_ROOT / "pyproject.toml").open("rb") as fh:
        return tomllib.load(fh)["project"]["version"]


def _cli_version() -> str:
    # click.version_option renders "<prog>, version <x.y.z>".
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0, result.output
    match = re.search(r"(\d+\.\d+\.\d+)", result.output)
    assert match, f"could not parse a version from CLI output: {result.output!r}"
    return match.group(1)


def _site() -> dict:
    return json.loads((REPO_ROOT / "web" / "site.json").read_text(encoding="utf-8"))


def _site_content_version() -> str:
    return _site()["content_version"].removeprefix("v")


def _site_meta_content_version() -> str:
    return _site()["meta"]["content_version"].removeprefix("v")


def _site_footer_version() -> str:
    # footer.tag reads "<version> · Python 3.12+ · Apache-2.0".
    match = re.match(r"(\d+\.\d+\.\d+)", _site()["footer"]["tag"])
    assert match, f"could not parse a version from footer.tag: {_site()['footer']!r}"
    return match.group(1)


def _readme_banner_version(name: str) -> str:
    # Both READMEs carry "`vX.Y.Z` · `Python 3.12+` · [Apache-2.0](LICENSE)".
    text = (REPO_ROOT / name).read_text(encoding="utf-8")
    match = re.search(r"`v(\d+\.\d+\.\d+)`\s*·", text)
    assert match, f"no release banner version found in {name}"
    return match.group(1)


def _demo_results_version() -> str:
    data = json.loads(
        (REPO_ROOT / "docs" / "demo-results.json").read_text(encoding="utf-8")
    )
    return data["version"]


def _changelog_head_version() -> str:
    # The first `## [x.y.z] - date` heading, skipping `## [Unreleased]`.
    text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    match = re.search(r"^## \[(\d+\.\d+\.\d+)\]", text, re.MULTILINE)
    assert match, "no versioned release heading found in CHANGELOG.md"
    return match.group(1)


def test_all_version_surfaces_are_in_lockstep() -> None:
    """Every version surface reads the same value; the site no longer drifts."""
    surfaces = {
        "VERSION": _version_file(),
        "__version__": __version__,
        "pyproject.toml": _pyproject_version(),
        "cli --version": _cli_version(),
        "web/site.json content_version": _site_content_version(),
        "web/site.json meta.content_version": _site_meta_content_version(),
        "web/site.json footer.tag": _site_footer_version(),
        "README.md banner": _readme_banner_version("README.md"),
        "README.en.md banner": _readme_banner_version("README.en.md"),
        "docs/demo-results.json version": _demo_results_version(),
        "CHANGELOG head": _changelog_head_version(),
    }
    drifted = {name: val for name, val in surfaces.items() if val != EXPECTED}
    assert not drifted, (
        f"version surfaces drifted out of lockstep (expected {EXPECTED!r}): {drifted}"
    )
