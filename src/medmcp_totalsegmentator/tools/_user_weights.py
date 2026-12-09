"""Licence-gated tasks run with the user's own TotalSegmentator licence and weights.

``tissue_types`` (subcutaneous fat, torso fat, skeletal muscle) and ``tissue_4_types``
(the same plus intermuscular fat) are served by upstream's licence backend: a licence
number is free for non-commercial use and paid for commercial use. Their weights are
not Apache-2.0, so they are never baked into the public image, and the stack runs with
``--network none``, so it cannot fetch them either.

Instead the user sets them up once on a computer with network access, with their own
licence, and copies the result into the workspace's state folder (MedMCP's file
convention, :mod:`medmcp_totalsegmentator._outputs`):
``<workspace>/.medmcp-workspace/models/totalsegmentator/`` -- a TotalSegmentator home
folder holding ``config.json`` (written by ``totalseg_set_license``) and
``nnunet/results/<dataset folder>/`` (written by ``totalseg_download_weights``). A
folder set up earlier at ``<workspace>/.medmcp/models/totalsegmentator/`` (the place
before the convention) is still read where it is; it is never moved, since it holds
the user's licence file.

The licence number stays in that ``config.json``. TotalSegmentator reads it itself at
inference time (an offline check: upstream's ``has_valid_license_offline`` only looks
at its format, it contacts no server). This module never opens the file, never takes
the number as an argument and removes it from any error text it passes on. The user's
folder is never written to except for the weights marker below: each run works on a
per-run copy of ``config.json`` (see ``_run_totalseg``), so upstream's own writes
(prediction counter, telemetry switch) land in a temporary folder.

Trust model for the weights. The checkpoints are Python pickles, loaded with
``weights_only=False``, so a swapped file runs code. Upstream publishes no hashes for
these licensed weights and they cannot be downloaded without a licence, so no hash can
be pinned in this package. Instead the first run records the SHA-256 of every file in
the task's weights folder in ``medmcp-weights.sha256.json`` next to them (trust on
first use: the user vouches for what they copied in), and every later run refuses to
start if any file changed, appeared or disappeared. A user who replaces the weights on
purpose (e.g. for a new TotalSegmentator version) deletes that marker file.
"""

import hashlib
import importlib.metadata
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from medmcp_totalsegmentator import _outputs
from medmcp_totalsegmentator.tools import _catalog
from medmcp_totalsegmentator.tools._workspace import workspace_root

LICENCE_URL = "https://backend.totalsegmentator.com/license-academic/"

# Where the tools look, relative to the workspace: the workspace state folder.
DEFAULT_RELATIVE = Path(_outputs.STATE_DIR, "models", "totalsegmentator")
# Where they looked before MedMCP's file convention; still read when the new one is absent.
LEGACY_RELATIVE = _outputs.legacy_state("models", "totalsegmentator")
# Overrides the location (host-native development; tests).
ENV_OVERRIDE = "MEDMCP_TOTALSEG_USER_DIR"

CONFIG_FILE = "config.json"
MARKER_FILE = "medmcp-weights.sha256.json"
_CHECKPOINT = "checkpoint_final.pth"

# Upstream licence numbers are 18 characters: ``aca_`` + 14 letters and digits.
# Anything of that shape (with a digit or capital, so identifiers such as
# ``pin_memory`` in a traceback survive) is removed before text reaches the chat.
_LICENCE_PATTERN = re.compile(r"\b[a-z]{3}_(?=[a-z]*[A-Z0-9])[A-Za-z0-9]{14}\b")

HANDS_OFF = (
    "Never ask the user for the licence number, never open, copy or print config.json, "
    "and never put the licence number in a tool call."
)


class UserWeightsError(Exception):
    """A licence-gated task cannot run with the user-provided folder as it is."""

    status = "weights_required"


class UserWeightsMissingError(UserWeightsError, FileNotFoundError):
    """The user-provided weights or licence config for a licence-gated task are missing."""

    status = "weights_required"


class UserWeightsChangedError(UserWeightsError):
    """The user's weights differ from the ones recorded on first use."""

    status = "weights_changed"


def user_dir() -> Path | None:
    """The folder the tools read user-provided TotalSegmentator weights from.

    ``$MEDMCP_TOTALSEG_USER_DIR`` if set, else
    ``<workspace>/.medmcp-workspace/models/totalsegmentator``, or the older
    ``<workspace>/.medmcp/models/totalsegmentator`` when only that one exists;
    ``None`` when there is no workspace (a host-native development install without
    the override). Nothing is created or moved.
    """
    override = os.environ.get(ENV_OVERRIDE, "").strip()
    if override:
        return Path(override).expanduser()
    ws = workspace_root()
    if ws is None:
        return None
    current = ws / DEFAULT_RELATIVE
    legacy = ws / LEGACY_RELATIVE
    if not current.exists() and legacy.is_dir():
        return legacy
    return current


def totalseg_version() -> str:
    """The TotalSegmentator version installed in this stack."""
    try:
        return importlib.metadata.version("totalsegmentator")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - a hard dependency
        return "unknown"


def instructions(task: str, expected: Path | None, missing: list[str]) -> str:
    """What the user does, once, to make *task* available."""
    where = (
        str(expected)
        if expected is not None
        else f"<workspace>/{DEFAULT_RELATIVE.as_posix()} (inside your MedMCP workspace)"
    )
    folder = _catalog.user_weights_folder(task)
    lacking = "; ".join(missing) if missing else "nothing found"
    return (
        f"Task {task!r} needs TotalSegmentator weights that require a licence (free for "
        "non-commercial use, paid for commercial use), so they are not part of this stack, "
        f"and the stack has no network to fetch them. Missing: {lacking}.\n"
        "Set them up once, on a computer with internet access:\n"
        f"  1. Get a licence number: {LICENCE_URL} (non-commercial). Commercial use needs "
        "a commercial licence from the TotalSegmentator authors.\n"
        f"  2. pip install TotalSegmentator=={totalseg_version()}\n"
        "  3. Use a new, empty folder for TotalSegmentator's files, e.g. "
        "export TOTALSEG_HOME_DIR=$HOME/medmcp-totalseg\n"
        "  4. totalseg_set_license -l <your licence number>\n"
        f"  5. totalseg_download_weights -t {task}\n"
        f"  6. Copy that whole folder to {where}, so that {CONFIG_FILE} and "
        f"nnunet/results/{folder} are directly inside it.\n"
        "Then ask again. The licence number stays in that folder's config.json, which "
        "TotalSegmentator reads offline; MedMCP never reads or shows it, and runs on a "
        "temporary copy so your file is never changed. The first run records the "
        f"weights' SHA-256 in {MARKER_FILE} and later runs refuse changed weights. " + HANDS_OFF
    )


def find_user_weights(task: str) -> Path:
    """Return the user's TotalSegmentator home folder for *task*, after checking it.

    Checks that the folder has ``config.json`` (its content is not read) and the
    task's weights folder with at least one ``checkpoint_final.pth``.

    Raises:
        UserWeightsMissingError: something is missing; the message says what to do.
    """
    root = user_dir()
    if root is None:
        raise UserWeightsMissingError(instructions(task, None, ["no workspace found"]))
    missing: list[str] = []
    if not (root / CONFIG_FILE).is_file():
        missing.append(f"{root / CONFIG_FILE} (written by totalseg_set_license)")
    weights = _weights_dir(root, task)
    if not weights.is_dir() or next(weights.rglob(_CHECKPOINT), None) is None:
        missing.append(f"{weights} (written by totalseg_download_weights -t {task})")
    if missing:
        raise UserWeightsMissingError(instructions(task, root, missing))
    return root


def _weights_dir(root: Path, task: str) -> Path:
    return root / "nnunet" / "results" / _catalog.user_weights_folder(task)


def _hash_tree(folder: Path) -> dict[str, str]:
    """SHA-256 of every regular file under *folder*, keyed by its relative path."""
    hashes: dict[str, str] = {}
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
        hashes[path.relative_to(folder).as_posix()] = digest.hexdigest()
    return hashes


def verify_user_weights(task: str, root: Path) -> str | None:
    """Check the task's weights against the hashes recorded on first use.

    On first use the hashes are recorded in ``MARKER_FILE`` in *root* and a note saying
    so is returned. Later runs return ``None`` when nothing changed.

    Raises:
        UserWeightsChangedError: a file differs, appeared or disappeared since then.
    """
    folder_name = _catalog.user_weights_folder(task)
    current = _hash_tree(_weights_dir(root, task))
    marker = root / MARKER_FILE
    recorded: dict[str, Any] = {}
    if marker.is_file():
        try:
            loaded: object = json.loads(marker.read_text())
        except ValueError:
            loaded = None
        if not isinstance(loaded, dict):
            raise UserWeightsChangedError(
                f"{marker} is not readable, so the weights cannot be checked. If you set "
                "up the weights yourself, delete that file; the next run records them anew."
            )
        recorded = cast(dict[str, Any], loaded)
    entry: object = recorded.get(folder_name)
    if isinstance(entry, dict):
        files: object = cast(dict[str, Any], entry).get("files")
        expected = cast(dict[str, str], files) if isinstance(files, dict) else {}
        if expected != current:
            changed = sorted(
                name
                for name in set(expected) | set(current)
                if expected.get(name) != current.get(name)
            )
            raise UserWeightsChangedError(
                f"The weights in {_weights_dir(root, task)} are not the ones recorded on "
                f"first use (changed, added or removed: {', '.join(changed[:5])}"
                f"{' ...' if len(changed) > 5 else ''}). The checkpoints are Python pickles "
                "that run code when loaded, so the run was refused. If you replaced them "
                f"yourself (e.g. for a new TotalSegmentator version), delete {marker}; the "
                "next run records the new ones."
            )
        return None
    recorded[folder_name] = {
        "files": current,
        "totalsegmentator": totalseg_version(),
        "recorded": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    try:
        tmp = marker.with_name(marker.name + ".tmp")
        tmp.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n")
        tmp.replace(marker)
    except OSError as exc:
        return (
            f"First use of the {task} weights, but their SHA-256 could not be recorded "
            f"({exc.strerror}); later changes to them will not be detected."
        )
    return (
        f"First use of the {task} weights: their SHA-256 is now recorded in {marker}; "
        "later runs refuse to start if they change."
    )


def redact_licence(text: str) -> str:
    """Remove anything shaped like a licence number from *text*."""
    return _LICENCE_PATTERN.sub("<licence number removed>", text)


def is_licence_failure(stderr: str) -> bool:
    """Whether a failed run stopped at upstream's licence check."""
    lowered = stderr.lower()
    return (
        "requires a license" in lowered
        or "invalid license number" in lowered
        or "could not find config file" in lowered
    )
