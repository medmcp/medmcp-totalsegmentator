"""Whole-body CT and MR anatomy segmentation (TotalSegmentator) for the medmcp ecosystem."""

from importlib.metadata import PackageNotFoundError, version

# pyproject.toml is the only place the version is written; this reads it back
# from the installed distribution.
try:
    __version__ = version("medmcp-totalsegmentator")
except PackageNotFoundError:  # a source tree that is not installed
    __version__ = "0.0.0+local"
