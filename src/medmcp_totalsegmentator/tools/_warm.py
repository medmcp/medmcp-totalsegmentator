"""Run an inference runner in a warm worker process, or in a fresh one.

A runner is a module run as ``python -m <module> <request.json> <result.json>``: it
reads the request, does the work and writes the result, out of the MCP server's
process so its prints never reach the stdio stream the MCP framing owns, a crash
or an out-of-memory kills one call rather than the server, and the server itself
starts without importing torch. The price is paid on every call: a new process
imports torch and the model code and loads the weights before any work, 15-20 s
on a GPU for a call that then takes about as long again.

When the stack is started with ``MEDMCP_WARM_WORKERS=1`` (MedMCP's batch replay
does that; see ``medmcp.schedule`` in the core), a call goes to a **worker**
instead: one long-lived process per runner that imports the runner and its heavy
modules once and then serves request after request, the way the runner is run
fresh, with ``sys.argv`` set to the two files and ``main()`` called. Everything
the runner writes to its stdout or stderr during a request, from Python or from
native code, goes to a log file for that request, which is what the caller gets
back as ``stderr`` -- the same text a fresh process would have printed. The answer
comes back on a pipe of its own. A worker that has died (a crash, the out-of-memory
killer) is replaced on the next call and this call runs fresh; a request that
runs out of time kills the worker and raises :class:`subprocess.TimeoutExpired`
as a fresh process would.

Kept to the standard library: the server imports it, and the server stays light.
"""

from __future__ import annotations

import importlib
import json
import os
import select
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, cast

ENV_FLAG = "MEDMCP_WARM_WORKERS"
# A first start can download weights; after that a worker is ready in seconds.
_START_TIMEOUT_SEC = 900.0


@dataclass(frozen=True)
class Outcome:
    """What one run of a runner came to: its exit code and what it printed."""

    returncode: int
    stderr: str


def enabled() -> bool:
    """Whether calls may go to a warm worker (``MEDMCP_WARM_WORKERS``)."""
    return os.environ.get(ENV_FLAG, "").strip().lower() in {"1", "true", "yes", "on"}


class WorkerGoneError(RuntimeError):
    """The worker is not there to answer (it never started, or it died)."""


class _Worker:
    """One worker process for one runner module."""

    def __init__(self, module: str, preload: tuple[str, ...]) -> None:
        read_fd, write_fd = os.pipe()
        self.module = module
        self.proc = subprocess.Popen(
            [sys.executable, "-m", __name__, module, str(write_fd), *preload],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,  # never the MCP server's stdout
            stderr=None,  # start-up messages go where the server's own go
            pass_fds=(write_fd,),
            text=True,
            close_fds=True,
        )
        os.close(write_fd)
        self._answers = os.fdopen(read_fd, "r")
        self._ready = False

    def alive(self) -> bool:
        return self.proc.poll() is None

    def _answer(self, timeout: float | None) -> dict[str, object]:
        if timeout is not None:
            readable, _, _ = select.select([self._answers], [], [], timeout)
            if not readable:
                raise TimeoutError
        line = self._answers.readline()
        if not line:
            raise WorkerGoneError(f"the {self.module} worker exited ({self.proc.poll()})")
        return cast("dict[str, object]", json.loads(line))

    def wait_ready(self) -> None:
        if self._ready:
            return
        try:
            self._answer(_START_TIMEOUT_SEC)
        except TimeoutError as exc:
            self.kill()
            raise WorkerGoneError(f"the {self.module} worker did not start in time") from exc
        self._ready = True

    def run(self, request: Path, result: Path, log: Path, timeout: float | None) -> Outcome:
        self.wait_ready()
        message = {"request": str(request), "result": str(result), "log": str(log)}
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps(message) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise WorkerGoneError(f"the {self.module} worker is gone") from exc
        try:
            answer = self._answer(timeout)
        except TimeoutError:
            self.kill()
            raise subprocess.TimeoutExpired([self.module], timeout or 0.0) from None
        printed = log.read_text(errors="replace") if log.exists() else ""
        code = answer.get("code", 1)
        return Outcome(code if isinstance(code, int) else 1, printed)

    def kill(self) -> None:
        if self.alive():
            self.proc.kill()
        self.proc.wait()


_workers: dict[str, _Worker] = {}
_lock = threading.Lock()


def start(module: str, preload: tuple[str, ...] = ()) -> None:
    """Start *module*'s worker now, importing *preload* while the server answers."""
    with _lock:
        worker = _workers.get(module)
        if worker is None or not worker.alive():
            _workers[module] = _Worker(module, preload)


def run(
    module: str,
    request: Path,
    result: Path,
    *,
    timeout: float | None = None,
    preload: tuple[str, ...] = (),
) -> Outcome:
    """Run *module* on *request*, writing *result*: in the warm worker when enabled.

    Raises:
        subprocess.TimeoutExpired: The run took longer than *timeout* seconds.
    """
    if enabled():
        with _lock:
            worker = _workers.get(module)
            if worker is None or not worker.alive():
                worker = _workers[module] = _Worker(module, preload)
            try:
                return worker.run(request, result, request.with_suffix(".log"), timeout)
            except WorkerGoneError:
                worker.kill()
                _workers.pop(module, None)
            # Run this call fresh; the next one starts a new worker.
    completed = subprocess.run(
        [sys.executable, "-m", module, str(request), str(result)],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    return Outcome(completed.returncode, completed.stderr)


# ── The worker process ───────────────────────────────────────────────────────


def _serve_one(runner: ModuleType, module: str, message: dict[str, str]) -> int:
    """Run one request the way a fresh process would, its output into the log."""
    log_fd = os.open(message["log"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    sys.argv = [module, message["request"], message["result"]]
    try:
        main = cast("Callable[[], object]", runner.main)
        code: object = main()
    except SystemExit as exc:
        code = exc.code
    except BaseException:  # the runner's own failure: report it, keep serving
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, log_fd):
            os.close(fd)
        _release_gpu_memory()
    if code is None:
        return 0
    return code if isinstance(code, int) else 1


def _release_gpu_memory() -> None:
    """Hand back the memory a request's tensors left cached; the weights stay."""
    torch: Any = sys.modules.get("torch")  # no stubs: duck-typed housekeeping only
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # never let housekeeping end the worker
            pass


def _serve(module: str, answer_fd: int, preload: list[str]) -> None:
    answers = os.fdopen(answer_fd, "w")
    began = time.monotonic()
    for name in preload:
        try:
            importlib.import_module(name)
        except Exception:  # the runner will raise it in its own words
            traceback.print_exc()
    torch: Any = sys.modules.get("torch")  # no stubs: duck-typed start-up only
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.init()
        except Exception:
            pass
    runner = importlib.import_module(module)
    answers.write(json.dumps({"ready": True, "seconds": time.monotonic() - began}) + "\n")
    answers.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        code = _serve_one(runner, module, cast("dict[str, str]", json.loads(line)))
        answers.write(json.dumps({"code": code}) + "\n")
        answers.flush()


if __name__ == "__main__":
    _serve(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
