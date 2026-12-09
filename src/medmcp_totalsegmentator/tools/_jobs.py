"""Background-job records: everything lives in files in the workspace.

A batch job is a standalone process (``medmcp-totalsegmentator-job call
measure_body_composition_batch '<arguments>'``, see :mod:`medmcp_totalsegmentator.job`)
that needs nothing from the MCP server. It records its life in ``<registry>/<job_id>/``:

- ``state.json`` -- written by the job: status, pid, hostname, timestamps, exit code,
  error, a heartbeat refreshed every few seconds, progress, and the request it runs.
- ``job.log`` -- the job's output (TotalSegmentator's console output included).
- ``stop_requested`` -- written by ``stop_body_composition_batch``; the job checks for it.

``<registry>`` is ``<workspace>/.medmcp-workspace/totalsegmentator/jobs`` (MedMCP's
workspace state; records in the older ``<workspace>/.medmcp/totalsegmentator/jobs`` are
moved there on first use), or, when no workspace can be determined,
``<output_dir>/.medmcp-totalsegmentator/jobs``. The status tool
reads only these files and the per-case records in the output folder, never in-process
state, so it works from any container that mounts the workspace.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import socket
import time
from pathlib import Path
from typing import Any, Literal, cast

from medmcp_totalsegmentator import _outputs
from medmcp_totalsegmentator.tools._workspace import workspace_root

JsonDict = dict[str, Any]

STATE_FILE = "state.json"
LOG_FILE = "job.log"
STOP_FILE = "stop_requested"

# The job refreshes its heartbeat this often; seen from another container, a heartbeat
# older than STALE_AFTER_SEC means the job is gone.
HEARTBEAT_SEC = 10.0
STALE_AFTER_SEC = 45.0

ACTIVE = frozenset({"starting", "running"})
Status = Literal["starting", "running", "done", "failed", "stopped", "interrupted", "unknown"]

_SAFE = re.compile(r"[^A-Za-z0-9_.\-]+")


def registry(output_dir: Path) -> Path:
    """Folder holding every job record (see the module docstring)."""
    ws = workspace_root()
    if ws is not None:
        # create=False: the job makes its own folder when it starts.
        return _outputs.state_dir(
            "totalsegmentator",
            "jobs",
            legacy=[_outputs.legacy_state("totalsegmentator", "jobs")],
            workspace=ws,
            create=False,
        )
    return output_dir / ".medmcp-totalsegmentator" / "jobs"


def job_id_for(output_dir: Path) -> str:
    """Deterministic job id for one output folder, so a re-run finds the same record."""
    digest = hashlib.sha1(str(output_dir).encode()).hexdigest()[:8]
    return f"bodycomp-{_SAFE.sub('_', output_dir.name)[:40]}-{digest}"


def job_dir(reg: Path, job_id: str) -> Path:
    """Folder of one job's record.

    Raises:
        ValueError: ``job_id`` is not a plain folder name.
    """
    if not job_id or _SAFE.search(job_id) or job_id in {".", ".."}:
        raise ValueError(f"invalid job id: {job_id!r}")
    return reg / job_id


def read_state(jdir: Path) -> JsonDict | None:
    """The job's ``state.json``, or None if missing or unreadable."""
    try:
        data: object = json.loads((jdir / STATE_FILE).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return cast("JsonDict", data) if isinstance(data, dict) else None


def write_json(path: Path, data: JsonDict) -> None:
    """Atomically replace a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)


def pid_alive_here(state: JsonDict) -> bool:
    """Whether the job's pid is alive in this container (same hostname); zombies count dead."""
    pid = state.get("pid")
    if not isinstance(pid, int) or state.get("hostname") != socket.gethostname():
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    after = stat.rsplit(")", 1)[-1].split()
    return bool(after) and after[0] not in {"Z", "X"}


def effective_status(state: JsonDict | None, now: float | None = None) -> Status:
    """Status as reported to the user: a 'running' job whose process is gone is 'interrupted'."""
    if state is None:
        return "unknown"
    status = str(state.get("status", "unknown"))
    if status not in ACTIVE:
        return cast("Status", status) if status in {"done", "failed", "stopped"} else "unknown"
    if state.get("hostname") == socket.gethostname():
        return cast("Status", status) if pid_alive_here(state) else "interrupted"
    now = time.time() if now is None else now
    beat = state.get("heartbeat_at")
    if isinstance(beat, (int, float)) and now - float(beat) < STALE_AFTER_SEC:
        return cast("Status", status)
    return "interrupted"


def all_states(reg: Path) -> list[JsonDict]:
    """Every job record under *reg*, newest first."""
    found: list[JsonDict] = []
    if not reg.is_dir():
        return found
    for jdir in reg.iterdir():
        state = read_state(jdir)
        if state is not None:
            found.append(state)
    found.sort(key=lambda s: float(s.get("started_at") or 0), reverse=True)
    return found


def request_stop(jdir: Path) -> None:
    """Ask a running job to stop (it checks for this file)."""
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / STOP_FILE).write_text(str(time.time()))


def stop_requested(jdir: Path) -> bool:
    """Whether someone asked the job to stop."""
    return (jdir / STOP_FILE).exists()


def clear_stop(jdir: Path) -> None:
    """Remove a stale stop request before (re)starting a job."""
    with contextlib.suppress(FileNotFoundError):
        (jdir / STOP_FILE).unlink()


def read_tail(path: Path, max_chars: int = 1500) -> str:
    """The end of a text file ('' if unreadable)."""
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_chars))
            return fh.read().decode(errors="replace")
    except OSError:
        return ""


def fmt_minutes(seconds: float) -> str:
    """``3 h 05 min`` / ``12 min``."""
    minutes = max(0, round(seconds / 60))
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


# Set by a MedMCP core that runs stack jobs: how many background jobs it runs at a time.
MAX_JOBS_ENV = "MEDMCP_MAX_JOBS"


def max_jobs() -> int:
    """How many background jobs MedMCP runs at a time (the core's default: one)."""
    try:
        return max(1, int(os.environ.get(MAX_JOBS_ENV, "1").strip() or "1"))
    except ValueError:
        return 1


def slot_holder(reg: Path, exclude: str | None = None) -> JsonDict | None:
    """The running job that fills MedMCP's job slot, or None when a job can start.

    Looks at this stack's job records only (a job of another stack is invisible
    here; MedMCP itself refuses that case, see the tool's description). Returns the
    newest active record when at least ``max_jobs()`` jobs other than *exclude* run.
    """
    active = [
        s for s in all_states(reg) if s.get("job_id") != exclude and effective_status(s) in ACTIVE
    ]
    return active[0] if len(active) >= max_jobs() else None
