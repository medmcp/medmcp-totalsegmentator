"""Licence-gated tasks run with the user's own TotalSegmentator licence and weights.

``tissue_types`` (subcutaneous fat, torso fat, skeletal muscle) and ``tissue_4_types``
(the same plus intermuscular fat) are served by upstream's licence backend: a licence
number is free for non-commercial use and paid for commercial use. Their weights are
not Apache-2.0, so they are never baked into the public image, and the stack runs with
``--network none``, so it cannot fetch them either.

Instead the user sets them up once on a computer with network access, with their own
licence, and copies the result into the workspace:
``<workspace>/.medmcp/models/totalsegmentator/`` -- a TotalSegmentator home folder
holding ``config.json`` (written by ``totalseg_set_license``) and
``nnunet/results/<dataset folder>/`` (written by ``totalseg_download_weights``).

The licence number stays in that ``config.json``. TotalSegmentator reads it itself at
inference time (an offline check: upstream's ``has_valid_license_offline`` only looks
at its format, it contacts no server). This module never opens the file, never takes
the number as an argument and removes it from any error text it passes on.
"""

import importlib.metadata
import os
import re
from pathlib import Path

from medmcp_totalsegmentator.tools import _catalog
from medmcp_totalsegmentator.tools._workspace import workspace_root

LICENCE_URL = "https://backend.totalsegmentator.com/license-academic/"

# Where the tools look, relative to the workspace.
DEFAULT_RELATIVE = Path(".medmcp") / "models" / "totalsegmentator"
# Overrides the location (host-native development; tests).
ENV_OVERRIDE = "MEDMCP_TOTALSEG_USER_DIR"

CONFIG_FILE = "config.json"
_CHECKPOINT = "checkpoint_final.pth"

# Upstream licence numbers are 18 characters: ``aca_`` + 14 letters and digits.
# Anything of that shape (with a digit or capital, so identifiers such as
# ``pin_memory`` in a traceback survive) is removed before text reaches the chat.
_LICENCE_PATTERN = re.compile(r"\b[a-z]{3}_(?=[a-z]*[A-Z0-9])[A-Za-z0-9]{14}\b")

HANDS_OFF = (
    "Never ask the user for the licence number, never open, copy or print config.json, "
    "and never put the licence number in a tool call."
)


class UserWeightsMissingError(FileNotFoundError):
    """The user-provided weights or licence config for a licence-gated task are missing."""

    status = "weights_required"


def user_dir() -> Path | None:
    """The folder the tools read user-provided TotalSegmentator weights from.

    ``$MEDMCP_TOTALSEG_USER_DIR`` if set, else
    ``<workspace>/.medmcp/models/totalsegmentator``; ``None`` when there is no
    workspace (a host-native development install without the override).
    """
    override = os.environ.get(ENV_OVERRIDE, "").strip()
    if override:
        return Path(override).expanduser()
    ws = workspace_root()
    return ws / DEFAULT_RELATIVE if ws is not None else None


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
        "TotalSegmentator reads offline; MedMCP never reads, copies or shows it. " + HANDS_OFF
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
    weights = root / "nnunet" / "results" / _catalog.user_weights_folder(task)
    if not weights.is_dir() or next(weights.rglob(_CHECKPOINT), None) is None:
        missing.append(f"{weights} (written by totalseg_download_weights -t {task})")
    if missing:
        raise UserWeightsMissingError(instructions(task, root, missing))
    return root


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
