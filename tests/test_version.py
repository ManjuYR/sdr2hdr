"""Check that the importable package and distribution declare the same version."""

import tomllib
from pathlib import Path

from sdr2hdr import __version__


def test_package_version_matches_project_metadata():
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with project.open("rb") as metadata:
        assert __version__ == tomllib.load(metadata)["project"]["version"]
