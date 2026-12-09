"""MedMCP's file convention: where a tool writes and what it calls what it writes.

Copied unchanged from medmcp-template (``src/medmcp_template/_outputs.py``) into
every stack's package as ``_outputs.py``. Change it in the template and copy it
outward again; ``CONVENTION_VERSION`` says which copy a stack has. Standard
library only, so it runs in every stack image.

The layout (NAMING.md in medmcp-template has the full description)::

    <workspace>/
    ├── .medmcp-workspace/          licences, user weights, job records, stack state
    ├── BraTS/                      a data folder
    │   ├── .medmcp/                its dataset index and selections
    │   └── patient01/
    │       ├── FLAIR.nii.gz                                   the source
    │       ├── FLAIR_label-lesion_desc-lstai_mask.nii.gz      derived: beside it
    │       ├── FLAIR_label-lesion_desc-lstai_mask.json        what made it
    │       └── T1w_desc-hdbet_space-MNI152_desc-ants.nii.gz   a chain keeps the stem
    └── results/medmcp/<stack>/     everything else: tables, plots, reports

Rules, in the order a tool applies them:

1. A folder or file name the user asked for wins (``output_dir``, ``filename``).
2. What is derived from an image and is an image itself (a mask, a label map, a
   registered or resampled image, a transform) goes beside the source, named
   ``<source stem>[_space-X][_<key>-X…][_label-X]_desc-<method>[_<suffix>]``.
   A DICOM series is a folder: its derivatives go beside the folder. A source
   folder that cannot be written to sends them to
   ``results/medmcp/derived/<the source folder's path>``.
3. Everything else goes to ``results/medmcp/<stack>/``: a group's results
   directly, one case's under its source's folders
   (``results/medmcp/<stack>/BraTS/patient01/FLAIR_<what>.<ext>``).
4. Every file gets a ``.json`` sidecar: its sources, the tool, the settings.
5. Workspace state (licences, weights, job records, a stack's own data) lives in
   ``.medmcp-workspace/``; a data folder's index stays in its own ``.medmcp/``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

CONVENTION_VERSION = "1"

#: Workspace state: ``<workspace>/.medmcp-workspace/``.
STATE_DIR = ".medmcp-workspace"
#: A data folder's own index and selections: ``<data folder>/.medmcp/``.
DATASET_DIR = ".medmcp"
#: Where workspace state lived before CONVENTION_VERSION 1: ``<workspace>/.medmcp/``.
LEGACY_STATE_DIR = ".medmcp"
#: Results that are not images derived from an image: ``<workspace>/results/medmcp/``.
RESULTS_PARTS = ("results", "medmcp")
#: Image derivatives whose source folder cannot be written: ``results/medmcp/derived/``.
DERIVED_FALLBACK = "derived"

#: Extensions taken off a file name to get its stem, longest first.
IMAGE_EXTENSIONS = (
    ".nii.gz",
    ".nii",
    ".mgz",
    ".mgh",
    ".nrrd",
    ".nhdr",
    ".mha",
    ".mhd",
    ".dcm",
    ".ima",
)
#: Two-part extensions a plain ``Path.suffix`` would cut in half.
DOUBLE_EXTENSIONS = (".nii.gz", ".tar.gz", ".csv.gz", ".tsv.gz", ".json.gz")
#: Names whose kind the suffix says; anything else lowercase and alphanumeric is allowed.
SUFFIXES = {
    "mask": "one structure, binary",
    "dseg": "a label map; a .tsv beside it names the labels",
    "probseg": "probabilities of one or more structures",
    "xfm": "a spatial transform",
}

log = logging.getLogger(__name__)

_SYSTEM_MOUNT_PREFIXES = (
    "/proc",
    "/sys",
    "/dev",
    "/etc",
    "/usr",
    "/lib",
    "/lib64",
    "/bin",
    "/sbin",
    "/run",
    "/var/run",
    "/app",
    "/opt",
)
_PSEUDO_FS = frozenset(
    {"proc", "sysfs", "devpts", "mqueue", "cgroup", "cgroup2", "overlay", "devtmpfs", "nsfs"}
)


# ── The workspace ─────────────────────────────────────────────────────────────


def _unescape_mount(path: str) -> str:
    r"""Undo mountinfo's octal escaping (``\040`` for a space, etc.)."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), path)


def detect_workspace_mount(mountinfo: Path = Path("/proc/self/mountinfo")) -> Path | None:
    """The workspace bind mount inside a stack container, or ``None``.

    A stack container gets one bind mount from the core, the workspace at its own
    path, and no environment. This is the single top-level directory mount that is
    not part of the system (nested mounts inside it, such as a read-only data drive
    or a licence file, are ignored); ``None`` when there is none or more than one.
    """
    try:
        lines = mountinfo.read_text().splitlines()
    except OSError:
        return None
    candidates: list[str] = []
    for line in lines:
        left, sep, right = line.partition(" - ")
        if not sep:
            continue
        fields = left.split()
        fstype = right.split()[0] if right.split() else ""
        if len(fields) < 5 or fstype in _PSEUDO_FS:
            continue
        mount_point = _unescape_mount(fields[4])
        if mount_point == "/" or any(
            mount_point == p or mount_point.startswith(p + "/") for p in _SYSTEM_MOUNT_PREFIXES
        ):
            continue
        try:
            if not Path(mount_point).is_dir():
                continue
        except OSError:  # another user's mount: not ours, and not the workspace
            continue
        candidates.append(mount_point.rstrip("/"))
    top = sorted(
        {c for c in candidates if not any(c != o and c.startswith(o + "/") for o in candidates)}
    )
    return Path(top[0]) if len(top) == 1 else None


def workspace_root() -> Path | None:
    """The workspace: ``MEDMCP_WORKSPACE`` if set, else the container's bind mount."""
    env = os.environ.get("MEDMCP_WORKSPACE", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return detect_workspace_mount()


# ── Names ─────────────────────────────────────────────────────────────────────


def split_extension(name: str) -> tuple[str, str]:
    """``("FLAIR", ".nii.gz")`` from ``"FLAIR.nii.gz"``; ``(name, "")`` without one."""
    lower = name.lower()
    for ext in (*DOUBLE_EXTENSIONS, *IMAGE_EXTENSIONS):
        if lower.endswith(ext) and len(name) > len(ext):
            return name[: -len(ext)], name[-len(ext) :]
    stem, dot, ext = name.rpartition(".")
    if dot and stem:
        return stem, "." + ext
    return name, ""


def _is_series_file(path: Path) -> bool:
    """A single DICOM slice (its series, the folder, is the source)."""
    return path.suffix.lower() in (".dcm", ".ima")


def source_stem(source: str | Path) -> str:
    """The name derived files start with: the file name without its extension.

    A DICOM series (a folder, or one of its slices) is named after its folder.
    A trailing ``_`` or ``-`` is dropped (dcm2niix names a volume with no series
    description ``3000534_``), so the next part never follows a doubled separator.
    """
    path = Path(source)
    if _is_series_file(path):
        stem = path.parent.name
    elif path.is_dir():
        stem = path.name
    else:
        stem = split_extension(path.name)[0]
    return stem.rstrip("_-") or stem


def entity_value(value: str) -> str:
    """A value for a ``key-value`` part: letters and digits, words joined in camelCase.

    ``"lung upper lobe right"`` becomes ``lungUpperLobeRight``; ``"LST-AI"``
    becomes ``LSTAI``; ``"MNI152NLin2009cAsym"`` stays as it is. Hyphens and
    underscores are the separators of the name, so they cannot appear in a value.

    Raises:
        ValueError: nothing alphanumeric is left.
    """
    words = [w for w in re.split(r"[^A-Za-z0-9]+", value) if w]
    if not words:
        raise ValueError(f"no letters or digits in {value!r}")
    return words[0] + "".join(w[0].upper() + w[1:] for w in words[1:])


def method_value(method: str) -> str:
    """The ``desc-`` value of a method: lowercase letters and digits (``LST-AI`` → ``lstai``)."""
    value = re.sub(r"[^a-z0-9]+", "", method.lower())
    if not value:
        raise ValueError(f"no letters or digits in method {method!r}")
    return value


def derived_name(
    source: str | Path,
    *,
    desc: str,
    suffix: str | None = None,
    space: str | None = None,
    label: str | None = None,
    entities: Mapping[str, str] | None = None,
    ext: str | None = None,
) -> str:
    """The file name of something derived from *source*.

    ``<stem>[_space-X][_<key>-X…][_label-X]_desc-<method>[_<suffix>]<ext>``.

    Args:
        source: The image the result belongs to: the one whose grid it is on, or
            for a registration the image that moved.
        desc: The method that made it (``lstai``, ``hdbet``, ``ants``); made
            lowercase alphanumeric.
        suffix: What kind of file it is when that changed: ``mask``, ``dseg``,
            ``probseg``, ``xfm``, or another lowercase word (``thickness``).
            Leave it out for an image that is still the same kind of image (a
            registered or skull-stripped T1w).
        space: The space it was moved into (``MNI152``), for a registered image.
        label: The structure, for a mask or a probability map of one structure.
        entities: Further ``key-value`` parts, in order, before ``label``
            (e.g. ``{"to": "MNI152"}`` for a transform).
        ext: The extension; defaults to the source's (``.nii.gz`` for a DICOM
            series or a source without one).
    """
    parts = [source_stem(source)]
    if space:
        parts.append(f"space-{entity_value(space)}")
    for key, value in (entities or {}).items():
        parts.append(f"{method_value(key)}-{entity_value(value)}")
    if label:
        parts.append(f"label-{entity_value(label)}")
    parts.append(f"desc-{method_value(desc)}")
    if suffix:
        parts.append(method_value(suffix))
    return "_".join(parts) + (ext if ext is not None else _default_ext(source))


def _default_ext(source: str | Path) -> str:
    path = Path(source)
    if _is_series_file(path) or path.is_dir():
        return ".nii.gz"
    ext = split_extension(path.name)[1]
    return ext if ext.lower() in IMAGE_EXTENSIONS else ".nii.gz"


def result_name(what: str, ext: str, source: str | Path | None = None) -> str:
    """The file name of a result that is not an image derivative.

    ``[<source stem>_]<what><ext>``: ``FLAIR_lesion-volumes.csv`` for one case
    (:func:`result_path` puts it in the case's folder), ``cox_edss6.csv`` for a
    group. *what* keeps letters, digits, ``.``, ``_`` and ``-``; anything else
    becomes ``-``.
    """
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", what).strip("-._")
    if not safe:
        raise ValueError(f"no usable characters in {what!r}")
    if ext and not ext.startswith("."):
        ext = "." + ext
    return (f"{source_stem(source)}_{safe}" if source is not None else safe) + ext


# ── Places ────────────────────────────────────────────────────────────────────


def _writable(folder: Path) -> bool:
    """Whether new files can be made in *folder* (or, if missing, its nearest parent)."""
    probe = folder
    while not probe.exists():
        if probe.parent == probe:
            return False
        probe = probe.parent
    return probe.is_dir() and os.access(probe, os.W_OK | os.X_OK)


def results_root(workspace: Path | None = None) -> Path:
    """``<workspace>/results/medmcp`` (the current folder stands in for no workspace)."""
    ws = workspace if workspace is not None else workspace_root()
    return (ws if ws is not None else Path.cwd()).joinpath(*RESULTS_PARTS)


def derived_folder(
    source: str | Path, output_dir: str | Path | None = None, workspace: Path | None = None
) -> Path:
    """Where the image derivatives of *source* go (not created).

    *output_dir* when given; else the folder the source is in (for a DICOM
    series, the folder its folder is in); else, when that cannot be written or
    lies outside the workspace, the same path under ``results/medmcp/derived/``.
    """
    if output_dir is not None and str(output_dir).strip():
        return Path(output_dir).expanduser()
    path = Path(source).expanduser()
    series = path.parent if _is_series_file(path) else path
    folder = series.parent
    ws = workspace if workspace is not None else workspace_root()
    inside = ws is None or folder.resolve().is_relative_to(ws.resolve())
    if inside and _writable(folder):
        return folder
    resolved = folder.resolve()
    rel = (
        resolved.relative_to(ws.resolve())
        if ws is not None and resolved.is_relative_to(ws.resolve())
        else Path(*resolved.parts[1:])
    )
    fallback = results_root(ws) / DERIVED_FALLBACK / rel
    log.info("%s cannot be written; derivatives of %s go to %s", folder, path.name, fallback)
    return fallback


def derived_path(
    source: str | Path,
    *,
    desc: str,
    suffix: str | None = None,
    space: str | None = None,
    label: str | None = None,
    entities: Mapping[str, str] | None = None,
    ext: str | None = None,
    output_dir: str | Path | None = None,
    filename: str | None = None,
    workspace: Path | None = None,
) -> Path:
    """The path of an image derivative of *source*, its folder created.

    Name as :func:`derived_name`, place as :func:`derived_folder`. A *filename*
    the user asked for replaces the name, an *output_dir* the place.

    Raises:
        ValueError: the path would be the source itself.
    """
    folder = derived_folder(source, output_dir, workspace)
    name = (
        filename
        if filename
        else derived_name(
            source, desc=desc, suffix=suffix, space=space, label=label, entities=entities, ext=ext
        )
    )
    out = folder / name
    if out.expanduser().resolve() == Path(source).expanduser().resolve():
        raise ValueError(f"refusing to write over the source {source}")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def derived_set_folder(
    source: str | Path,
    *,
    desc: str,
    space: str | None = None,
    entities: Mapping[str, str] | None = None,
    output_dir: str | Path | None = None,
    workspace: Path | None = None,
) -> Path:
    """The folder for a set of files derived together (one mask per structure), created.

    ``<stem>[_space-X]_desc-<method>/`` beside the source; the files inside keep
    the names the method gives them (``liver.nii.gz``). Its sidecar is
    ``<folder>.json`` beside it. With *output_dir*, the folder is made inside it.
    """
    name = derived_name(source, desc=desc, space=space, entities=entities, ext="")
    folder = derived_folder(source, output_dir, workspace) / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def results_dir(
    stack: str, output_dir: str | Path | None = None, workspace: Path | None = None
) -> Path:
    """Where *stack*'s non-image results go, created: *output_dir* or ``results/medmcp/<stack>``."""
    if output_dir is not None and str(output_dir).strip():
        folder = Path(output_dir).expanduser()
    else:
        folder = results_root(workspace) / stack
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def result_path(
    stack: str,
    what: str,
    ext: str,
    *,
    source: str | Path | None = None,
    output_dir: str | Path | None = None,
    filename: str | None = None,
    workspace: Path | None = None,
) -> Path:
    """The path of a non-image result, its folder created (name as :func:`result_name`).

    A group's result goes straight into ``results/medmcp/<stack>/``. One case's
    result (*source* given) goes under the same folders there as its source has
    in the workspace, so cases whose files share a name (``patient01/FLAIR.nii.gz``,
    ``patient02/FLAIR.nii.gz``) do not overwrite each other:
    ``results/medmcp/neuro-ms/BraTS/patient01/FLAIR_lesion-stats.csv``. A named
    *output_dir* takes the file as it is, a named *filename* replaces the name.
    """
    folder = results_dir(stack, output_dir, workspace)
    if source is not None and not (output_dir is not None and str(output_dir).strip()):
        folder = folder / case_folder(source, workspace)
        folder.mkdir(parents=True, exist_ok=True)
    return folder / (filename if filename else result_name(what, ext, source))


def case_folder(source: str | Path, workspace: Path | None = None) -> Path:
    """The folder a source lies in, relative to the workspace (a series: its folder's).

    ``BraTS/patient01`` for ``<workspace>/BraTS/patient01/FLAIR.nii.gz``; for a
    source outside the workspace its absolute folder without the leading ``/``.
    """
    path = Path(source).expanduser()
    series = path.parent if _is_series_file(path) else path
    folder = series.parent.resolve()
    ws = workspace if workspace is not None else workspace_root()
    if ws is not None and folder.is_relative_to(ws.resolve()):
        return folder.relative_to(ws.resolve())
    return Path(*folder.parts[1:])


# ── Sidecars and label tables ─────────────────────────────────────────────────


def sidecar_path(path: str | Path) -> Path:
    """``X.json`` for ``X.nii.gz`` or a folder ``X``; ``X_provenance.json`` for ``X.json``."""
    p = Path(path)
    stem, ext = split_extension(p.name)
    if ext.lower() == ".json":
        return p.with_name(f"{stem}_provenance.json")
    if p.is_dir() or not ext:
        return p.with_name(p.name + ".json")
    return p.with_name(stem + ".json")


def _package_version(stack: str) -> str | None:
    for dist in (f"medmcp-{stack}", f"medmcp_{stack}", stack):
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    return None


def write_sidecar(
    path: str | Path,
    *,
    stack: str,
    tool: str,
    sources: Sequence[str | Path] | str | Path,
    parameters: Mapping[str, object] | None = None,
    version: str | None = None,
    extra: Mapping[str, object] | None = None,
) -> Path:
    """Write (or update) the ``.json`` sidecar that says what made *path*.

    Keys follow BIDS derivatives: ``Sources`` and ``GeneratedBy``, plus the
    tool's ``Parameters``, the time and the convention version. A sidecar that is
    already there (dcm2niix's acquisition metadata beside a converted image) is
    kept and these keys are added to it.

    Args:
        path: The file or folder written.
        stack: The stack's short name (``neuro-ms``).
        tool: The tool's name (``lst_ai_segment``).
        sources: The input file(s) it was made from.
        parameters: The settings that shaped the result (no secrets, no file
            contents); anything not JSON becomes its ``str``.
        version: The stack's version; looked up from the installed package if omitted.
        extra: Further keys.
    """
    out = sidecar_path(path)
    srcs = [sources] if isinstance(sources, str | Path) else list(sources)
    record: dict[str, object] = {}
    if out.exists():
        try:
            loaded: object = json.loads(out.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                record.update(loaded)  # pyright: ignore[reportUnknownArgumentType]
        except (OSError, ValueError):
            pass
    generated: dict[str, object] = {"Name": f"medmcp-{stack}", "Tool": tool}
    ver = version or _package_version(stack)
    if ver:
        generated["Version"] = ver
    record.update(
        {
            "GeneratedBy": [generated],
            "Sources": [str(s) for s in srcs],
            "Parameters": dict(parameters or {}),
            "Created": datetime.now(UTC).isoformat(timespec="seconds"),
            "MedMCPConvention": CONVENTION_VERSION,
            **dict(extra or {}),
        }
    )
    out.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return out


def label_table_path(dseg: str | Path) -> Path:
    """``X_dseg.tsv`` beside ``X_dseg.nii.gz``."""
    p = Path(dseg)
    return p.with_name(split_extension(p.name)[0] + ".tsv")


def write_label_table(dseg: str | Path, labels: Mapping[int, str]) -> Path:
    """Write the ``index``/``name`` table that names a label map's labels (BIDS ``_dseg.tsv``)."""
    out = label_table_path(dseg)
    rows = ["index\tname", *(f"{i}\t{labels[i]}" for i in sorted(labels) if i != 0)]
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return out


# ── Workspace state ───────────────────────────────────────────────────────────


def state_dir(
    *parts: str,
    legacy: Iterable[str | Path] = (),
    workspace: Path | None = None,
    create: bool = True,
) -> Path:
    """``<workspace>/.medmcp-workspace/<parts…>``, moving an old location there first.

    Args:
        parts: The sub-folder (``"licenses"``, ``"models", "flames"``, ``"nnunet"``).
        legacy: Where this state lived before (absolute, or relative to the
            workspace). The first one that exists is moved here when the new
            folder does not exist yet or is empty; when both hold files the old
            one is left alone and a warning logged.
        workspace: The workspace root; detected when omitted.
        create: Make the folder.

    Raises:
        RuntimeError: no workspace could be determined.
    """
    ws = workspace if workspace is not None else workspace_root()
    if ws is None:
        raise RuntimeError("no workspace: set MEDMCP_WORKSPACE")
    target = ws.joinpath(STATE_DIR, *parts)
    for old in legacy:
        old_path = Path(old) if Path(old).is_absolute() else ws / old
        if old_path.exists() and old_path.resolve() != target.resolve():
            migrate(old_path, target)
            break
    if create:
        target.mkdir(parents=True, exist_ok=True)
    return target


def legacy_state(*parts: str) -> Path:
    """A path in the old state folder, relative to the workspace (``.medmcp/<parts…>``)."""
    return Path(LEGACY_STATE_DIR, *parts)


def migrate(old: Path, new: Path) -> bool:
    """Move *old* to *new* unless *new* already holds something; True if moved."""
    if not old.exists():
        return False
    if new.exists() and (not new.is_dir() or any(new.iterdir())):
        log.warning("%s and %s both exist; the old one is left as it is", old, new)
        return False
    new.parent.mkdir(parents=True, exist_ok=True)
    if new.is_dir():
        new.rmdir()
    shutil.move(str(old), str(new))
    log.info("moved %s to %s", old, new)
    return True
