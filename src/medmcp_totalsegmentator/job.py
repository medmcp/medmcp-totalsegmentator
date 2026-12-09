r"""``medmcp-totalsegmentator-job``: the standalone entrypoint for body composition batches.

``measure_body_composition_batch`` calls run here, never in the MCP server. The job needs
nothing from the server: it takes the tool call's arguments, validates them exactly as
the tool does, runs the cases one after the other and records its state and log in the
workspace (see :mod:`medmcp_totalsegmentator.tools._jobs`). It is launched

- by a MedMCP core that runs stack jobs, in a container of its own, from the approved
  tool call (the image's ``org.medmcp.stack`` label names
  ``medmcp-totalsegmentator-job call`` as its job runner);
- without such a core, by the tool as a detached process inside the stack container;
- by hand: ``docker run ... <image> medmcp-totalsegmentator-job call
  measure_body_composition_batch '{...}'``.

Each case runs in a child process of its own (``medmcp-totalsegmentator-job case
<job_dir> <case_id>``, own process group), so a stop ends TotalSegmentator with it and a
crash in one case does not end the batch.

Exit code 0 = the batch went through (failed cases are recorded, not fatal), 1 = failed
or refused, 2 = bad arguments or already running, 143 = stopped.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from medmcp_totalsegmentator.tools import _jobs

JsonDict = dict[str, Any]

EXIT_STOPPED = 143
JOB_TOOLS = frozenset({"measure_body_composition_batch"})
LOG_PREFIX = "[medmcp-totalsegmentator]"
REQUEST_FILE = "request.json"
# Set by a MedMCP core that runs stack jobs.
JOB_ID_ENV = "MEDMCP_JOB_ID"
# A JSON file the core shows in its jobs list: {"fraction": 0..1, "text": "..."}.
CORE_PROGRESS_ENV = "MEDMCP_JOB_PROGRESS"


def core_progress(state: JsonDict) -> JsonDict:
    """Cases finished, the current case and time left, as the core's jobs list shows it."""
    p: JsonDict = dict(state.get("progress") or {})
    total = max(1, int(p.get("total") or 1))
    finished = int(p.get("finished") or 0)
    parts = [f"{finished}/{total} cases"]
    if p.get("failed"):
        parts.append(f"{p['failed']} failed")
    if p.get("current"):
        parts.append(str(p["current"]))
    mean = p.get("case_sec_mean")
    if isinstance(mean, (int, float)) and finished < total:
        parts.append(f"~{_jobs.fmt_minutes((total - finished) * float(mean))} left")
    return {"fraction": round(finished / total, 4), "text": " · ".join(parts)[:120]}


def _write_core_progress(state: JsonDict) -> None:
    """Best effort: a job without a core, or an unwritable progress file, still runs."""
    target = os.environ.get(CORE_PROGRESS_ENV, "").strip()
    if not target:
        return
    with contextlib.suppress(Exception):
        tmp = Path(target).with_suffix(".tmp")
        tmp.write_text(json.dumps(core_progress(state)), encoding="utf-8")
        os.replace(tmp, target)


class _Job:
    """Owns one job's state file, heartbeat and stop handling."""

    def __init__(self, jdir: Path, state: JsonDict) -> None:
        self.jdir = jdir
        self.state = state
        self.lock = threading.Lock()
        self.finished = threading.Event()
        self.child: subprocess.Popen[bytes] | None = None

    def update(self, changes: JsonDict) -> None:
        with self.lock:
            self.state.update(changes)
            self.state["heartbeat_at"] = time.time()
            _jobs.write_json(self.jdir / _jobs.STATE_FILE, self.state)

    def finish(self, status: str, exit_code: int, **extra: Any) -> None:
        self.finished.set()
        self.update({"status": status, "exit_code": exit_code, "finished_at": time.time(), **extra})
        _write_core_progress(self.state)

    def heartbeat_loop(self) -> None:
        while not self.finished.wait(_jobs.HEARTBEAT_SEC):
            with contextlib.suppress(OSError):
                self.update({})
            _write_core_progress(self.state)
            if _jobs.stop_requested(self.jdir):
                self.stop()

    def stop(self) -> None:
        """Record 'stopped', end the running case (its process group) and this process."""
        if not self.finished.is_set():
            with contextlib.suppress(OSError):
                self.finish("stopped", EXIT_STOPPED, error="stopped before every case was done")
        if self.child is not None:
            with contextlib.suppress(OSError):
                os.killpg(self.child.pid, signal.SIGTERM)
            with contextlib.suppress(Exception):
                self.child.wait(timeout=10)
            with contextlib.suppress(OSError):
                os.killpg(self.child.pid, signal.SIGKILL)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(EXIT_STOPPED)


def _redirect_output(log_path: Path) -> None:
    """Send this process's stdout/stderr (fd 1 and 2) to the job log, appending."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)


def run(request: JsonDict) -> int:
    """Run the batch for a validated request. Returns the process exit code."""
    from medmcp_totalsegmentator.tools.body_composition_batch import (
        CASE_RECORD,
        case_state,
        read_case,
        write_summary,
    )

    reg = Path(str(request["registry"]))
    job_id = str(request["job_id"])
    jdir = _jobs.job_dir(reg, job_id)
    previous = _jobs.read_state(jdir)
    if (
        previous is not None
        and previous.get("pid") != os.getpid()
        and _jobs.effective_status(previous) in _jobs.ACTIVE
    ):
        print(f"job {job_id} is already running (pid {previous.get('pid')})", file=sys.stderr)
        return 2
    log_path = jdir / _jobs.LOG_FILE
    print(f"{LOG_PREFIX} job {job_id}: logging to {log_path}", flush=True)
    _redirect_output(log_path)
    _jobs.write_json(jdir / REQUEST_FILE, request)

    cases: list[JsonDict] = list(request["cases"])
    state: JsonDict = {
        "job_id": job_id,
        "kind": "body-composition-batch",
        "status": "starting",
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "started_at": time.time(),
        "finished_at": None,
        "exit_code": None,
        "error": None,
        "job_dir": str(jdir),
        "core_job_id": os.environ.get(JOB_ID_ENV) or None,
        "progress": {
            "total": len(cases),
            "finished": 0,
            "done": 0,
            "failed": 0,
            "skipped": 0,
            "rerun_inputs_changed": 0,
        },
        "request": {k: v for k, v in request.items() if k != "registry"},
    }
    job = _Job(jdir, state)
    job.update({})

    def _on_sigterm(signum: int, frame: object) -> None:
        job.stop()

    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigterm)
    threading.Thread(target=job.heartbeat_loop, name="heartbeat", daemon=True).start()

    outdir = Path(str(request["output_dir"]))
    settings: JsonDict = request["settings"]
    progress: JsonDict = dict(state["progress"])
    times: list[float] = []
    job.update({"status": "running"})
    write_summary(request)
    for case in cases:
        if _jobs.stop_requested(jdir):
            job.stop()
        case_id = str(case["case_id"])
        reuse = case_state(outdir / case_id, settings, case)
        if reuse == "done":
            progress["skipped"] += 1
            progress["finished"] += 1
            job.update({"progress": dict(progress)})
            continue
        if reuse == "inputs_changed":
            progress["rerun_inputs_changed"] = int(progress.get("rerun_inputs_changed", 0)) + 1
            print(f"{LOG_PREFIX} case {case_id}: the CT changed, running it again", flush=True)
        progress["current"] = case_id
        job.update({"progress": dict(progress)})
        _write_core_progress(job.state)
        print(
            f"{LOG_PREFIX} {time.strftime('%Y-%m-%d %H:%M:%S')} case {case_id} "
            f"({progress['finished'] + 1}/{len(cases)})",
            flush=True,
        )
        t0 = time.monotonic()
        t_wall = time.time()
        cmd = [sys.executable, "-m", "medmcp_totalsegmentator.job", "case", str(jdir), case_id]
        try:
            job.child = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=sys.stdout,
                stderr=sys.stderr,
                start_new_session=True,  # own process group, so a stop takes the model run too
            )
            code = job.child.wait()
        except OSError as exc:
            code = -1
            print(f"{LOG_PREFIX} case {case_id} could not start: {exc}", flush=True)
        job.child = None
        rec = read_case(outdir / case_id)
        if rec is None or float(rec.get("started_at") or 0) < t_wall - 5:
            # The child died before writing its record (killed, out of memory).
            rec = {
                **case,
                "status": "failed",
                "settings": settings,
                "error": f"the case process ended with exit code {code} without a result: "
                + _jobs.read_tail(log_path, 400).strip(),
                "started_at": time.time(),
                "finished_at": time.time(),
            }
            _jobs.write_json(outdir / case_id / CASE_RECORD, rec)
        times.append(time.monotonic() - t0)
        progress["finished"] += 1
        progress["done" if rec.get("status") == "done" else "failed"] += 1
        progress["case_sec_mean"] = round(sum(times) / len(times), 1)
        progress["current"] = None
        print(
            f"{LOG_PREFIX} case {case_id}: {rec.get('status')}"
            + (f" ({rec.get('error')})" if rec.get("error") else ""),
            flush=True,
        )
        job.update({"progress": dict(progress)})
        write_summary(request)
    job.finish("done", 0)
    print(
        f"{LOG_PREFIX} job {job_id} done: {progress['done']} done, {progress['failed']} failed, "
        f"{progress['skipped']} already done before, {progress['rerun_inputs_changed']} run "
        "again because their input changed",
        flush=True,
    )
    return 0


def run_one_case(jdir: Path, case_id: str) -> int:
    """The ``case`` subcommand: one case of the batch whose request is in *jdir*."""
    from medmcp_totalsegmentator.tools.body_composition_batch import run_case

    request: JsonDict = json.loads((jdir / REQUEST_FILE).read_text())
    case = next((c for c in request["cases"] if str(c["case_id"]) == case_id), None)
    if case is None:
        print(f"no case {case_id!r} in the request", file=sys.stderr)
        return 2
    rec = run_case(request, case)
    return 0 if rec.get("status") == "done" else 1


def call(tool: str, arguments: str) -> int:
    """Run the ``call`` subcommand: a tool call's arguments, validated, then ``run``.

    The arguments are the ones the person approved, so they go through the same checks
    (and the same type coercion FastMCP applies) as in the tool.
    """
    from pydantic import ValidationError, validate_call

    from medmcp_totalsegmentator.tools.body_composition_batch import prepare_batch

    if tool not in JOB_TOOLS:
        print(f"{tool} cannot run as a job", file=sys.stderr)
        return 2
    try:
        parsed: object = json.loads(arguments)
    except json.JSONDecodeError as exc:
        print(f"arguments are not JSON: {exc}", file=sys.stderr)
        return 2
    if not isinstance(parsed, dict):
        print("arguments must be a JSON object", file=sys.stderr)
        return 2
    kwargs: JsonDict = parsed  # pyright: ignore[reportUnknownVariableType]
    try:
        request = validate_call(prepare_batch)(**kwargs)
    except (ValidationError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"{tool} refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return run(request)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="medmcp-totalsegmentator-job",
        description="medmcp-totalsegmentator background jobs",
    )
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("call", help="run an approved tool call as a job")
    c.add_argument("tool", choices=sorted(JOB_TOOLS))
    c.add_argument("arguments", help="the tool call's arguments, as one JSON object")
    one = sub.add_parser("case", help="(internal) run one case of a running batch")
    one.add_argument("job_dir")
    one.add_argument("case_id")
    return p


def main(argv: list[str] | None = None) -> None:
    """Console-script entry point."""
    args = _parser().parse_args(argv)
    if args.command == "case":
        code = run_one_case(Path(args.job_dir), args.case_id)
    else:
        code = call(args.tool, args.arguments)
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(code)


if __name__ == "__main__":
    main()
