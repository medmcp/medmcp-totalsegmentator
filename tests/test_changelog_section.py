"""The release notes script that the image workflow runs on a release tag."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "changelog_section.py"

CHANGELOG = """# Changelog

## [Unreleased]

## [0.2.0] - 2026-11-29

### Added

- A tool.

## [0.1.0] - 2026-11-01

### Fixed

- A bug.
"""


def _run(tmp_path: Path, version: str) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "CHANGELOG.md"
    path.write_text(CHANGELOG)
    return subprocess.run(
        [sys.executable, str(SCRIPT), version, "--changelog", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_prints_only_that_versions_section(tmp_path: Path) -> None:
    """The notes are the section's body, without its heading or the next release."""
    out = _run(tmp_path, "0.2.0")
    assert out.returncode == 0, out.stderr
    assert "- A tool." in out.stdout
    assert "A bug" not in out.stdout
    assert "## [0.2.0]" not in out.stdout


@pytest.mark.parametrize("version", ["0.3.0", "1.0.0"])
def test_a_missing_section_stops_the_release(tmp_path: Path, version: str) -> None:
    """No section for the tagged version is an error, not empty release notes."""
    assert _run(tmp_path, version).returncode != 0
