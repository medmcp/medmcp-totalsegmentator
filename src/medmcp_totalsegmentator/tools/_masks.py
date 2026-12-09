"""Reading segmentation masks by structure name, whatever form they were written in.

``segment_anatomy`` writes either one multilabel volume (``*_dseg.nii.gz`` with its
label table ``*_dseg.tsv`` next to it; before MedMCP's file convention a
``*_labels.csv``) or a folder of binary masks (``<structure>.nii.gz``);
reference datasets usually come as such a folder too. A :class:`MaskSet` indexes any
mix of these by structure name and reads a mask only when it is asked for.
"""

import csv
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np

from medmcp_totalsegmentator import _outputs
from medmcp_totalsegmentator.tools._ts import nii_stem

_load = cast(Callable[[str], Any], nib.load)  # pyright: ignore[reportUnknownMemberType]


def load_image(path: Path) -> Any:
    """Load a NIfTI image (typed loosely: nibabel ships no stubs for its images)."""
    return _load(str(path))


@dataclass
class _Source:
    """Where one structure's mask lives: a binary file, or a label in a multilabel file."""

    path: Path
    label: int | None  # None: binary mask (any non-zero voxel)


@dataclass
class MaskSet:
    """Structure name -> mask, from any mix of multilabel files and binary masks."""

    sources: dict[str, _Source] = field(default_factory=lambda: {})
    _cache: dict[Path, Any] = field(default_factory=lambda: {})

    def names(self) -> list[str]:
        """Every structure name found, sorted."""
        return sorted(self.sources)

    def has(self, name: str) -> bool:
        """Whether a mask named *name* was found."""
        return name in self.sources

    def files(self) -> list[Path]:
        """Every file a mask would be read from."""
        return sorted({s.path for s in self.sources.values()})

    def image(self, name: str) -> Any:
        """The NIfTI image holding *name* (header and affine; data is read lazily)."""
        return load_image(self.sources[name].path)

    def _data(self, path: Path) -> Any:
        if path not in self._cache:
            self._cache[path] = np.asanyarray(load_image(path).dataobj)
        return self._cache[path]

    def mask(self, name: str) -> Any:
        """The boolean mask of *name*, as a full volume."""
        source = self.sources[name]
        data = self._data(source.path)
        return data == source.label if source.label is not None else data != 0

    def union(self, names: list[str]) -> Any:
        """The union of several masks (all must exist)."""
        out = self.mask(names[0]).copy()
        for name in names[1:]:
            out |= self.mask(name)
        return out


def _label_table_for(path: Path) -> Path | None:
    """The label table next to a multilabel file.

    ``X_dseg.tsv`` (``index``, ``name``; MedMCP's file convention), else the
    ``X_labels.csv`` (``label``, ``structure``) segment_anatomy wrote before it.
    """
    stem = nii_stem(path)
    base = stem[: -len("_dseg")] if stem.endswith("_dseg") else stem
    for candidate in (
        _outputs.label_table_path(path),
        path.with_name(f"{base}_labels.csv"),
        path.with_name(f"{stem}_labels.csv"),
    ):
        if candidate.is_file():
            return candidate
    return None


def _read_label_table(path: Path) -> dict[int, str]:
    tsv = path.suffix.lower() == ".tsv"
    index_key, name_key = ("index", "name") if tsv else ("label", "structure")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t" if tsv else ","))
    out: dict[int, str] = {}
    for row in rows:
        try:
            out[int(row[index_key])] = row[name_key].strip()
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"{path} is not a label table (needs columns {index_key},{name_key})"
            ) from exc
    return out


def _is_nifti(path: Path) -> bool:
    return path.name.endswith((".nii", ".nii.gz"))


def collect_masks(paths: list[Path]) -> MaskSet:
    """Index the masks in *paths* by structure name.

    Each path is one of: a multilabel ``*_dseg.nii.gz`` with its label table
    (``*_dseg.tsv``, or an older ``*_labels.csv``) next to it; a folder of binary
    masks named ``<structure>.nii.gz``; or one binary mask named
    ``<structure>.nii.gz``. A later path wins when two give the same name.

    Raises:
        FileNotFoundError: a path does not exist.
        ValueError: a multilabel file has no label table next to it.
    """
    masks = MaskSet()
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if path.is_dir():
            for item in sorted(path.iterdir()):
                if item.is_file() and _is_nifti(item):
                    masks.sources[nii_stem(item)] = _Source(item, None)
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Segmentation not found: {path}")
        lookup = _label_table_for(path)
        if lookup is not None:
            for label, name in _read_label_table(lookup).items():
                masks.sources[name] = _Source(path, label)
        elif nii_stem(path).endswith("_dseg"):
            raise ValueError(
                f"{path.name} is a multilabel segmentation but has no label table "
                f"({_outputs.label_table_path(path).name}) next to it; it cannot be "
                "read by structure name."
            )
        else:
            masks.sources[nii_stem(path)] = _Source(path, None)
    return masks
