"""The warm runner worker: same outcome as a fresh process, one process for many calls.

A stand-in runner module (written to a temporary folder put on ``PYTHONPATH``) does
what it is asked in its request: succeed, fail, exit with a code, raise, crash the
process or sleep, printing through Python and through the file descriptors as
native code would. It reports its process id and a counter kept in the module, so a
test can tell a warm worker (same process, counter growing) from fresh runs.
"""

import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from medmcp_totalsegmentator.tools import _warm

RUNNER = "fake_runner_for_warm_tests"

RUNNER_SOURCE = """
import json, os, sys, time

calls = 0


def main():
    global calls
    calls += 1
    request = json.loads(open(sys.argv[1]).read())
    print("python stdout", request["mode"])
    print("python stderr", request["mode"], file=sys.stderr)
    os.write(1, b"native stdout\\n")
    os.write(2, b"native stderr\\n")
    mode = request["mode"]
    if mode == "sleep":
        time.sleep(request["seconds"])
    if mode == "fail":
        return 2
    if mode == "exit":
        sys.exit(3)
    if mode == "raise":
        raise ValueError("runner broke")
    if mode == "crash":
        os._exit(9)
    with open(sys.argv[2], "w") as out:
        json.dump({"pid": os.getpid(), "calls": calls}, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""


@pytest.fixture
def runner_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Put the stand-in runner on the path of every process the tests start."""
    folder = tmp_path / "mods"
    folder.mkdir()
    (folder / f"{RUNNER}.py").write_text(RUNNER_SOURCE)
    monkeypatch.setenv("PYTHONPATH", str(folder))
    yield folder
    for worker in list(_warm._workers.values()):  # pyright: ignore[reportPrivateUsage]
        worker.kill()
    _warm._workers.clear()  # pyright: ignore[reportPrivateUsage]


def call(tmp_path: Path, name: str, mode: str, **extra: object) -> tuple[_warm.Outcome, Path]:
    """Run the stand-in runner once on a request of *mode*."""
    request = tmp_path / f"{name}.json"
    result = tmp_path / f"{name}.result.json"
    request.write_text(json.dumps({"mode": mode, **extra}))
    return _warm.run(RUNNER, request, result, timeout=extra.get("timeout")), result  # type: ignore[arg-type]


def warm_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start the stack as a batch replay would."""
    monkeypatch.setenv(_warm.ENV_FLAG, "1")


def test_off_by_default_every_call_is_a_fresh_process(runner_path: Path, tmp_path: Path) -> None:
    """Without the flag nothing changes: a new process per call, its stderr returned."""
    first, r1 = call(tmp_path, "a", "ok")
    second, r2 = call(tmp_path, "b", "ok")
    assert first.returncode == second.returncode == 0
    assert "python stderr ok" in first.stderr and "native stderr" in first.stderr
    assert json.loads(r1.read_text())["pid"] != json.loads(r2.read_text())["pid"]
    assert json.loads(r2.read_text())["calls"] == 1


def test_a_warm_worker_serves_many_calls_in_one_process(
    runner_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same process, module state kept; each call gets only its own output back."""
    warm_on(monkeypatch)
    outcomes = [call(tmp_path, f"r{i}", "ok") for i in range(3)]
    results = [json.loads(r.read_text()) for _, r in outcomes]
    assert len({r["pid"] for r in results}) == 1 and results[0]["pid"] != os.getpid()
    assert [r["calls"] for r in results] == [1, 2, 3]
    for outcome, _ in outcomes:
        assert outcome.returncode == 0
        # Python and native writes, to stdout and stderr: all of it, once.
        for line in ("python stdout ok", "python stderr ok", "native stdout", "native stderr"):
            assert outcome.stderr.count(line) == 1, outcome.stderr


@pytest.mark.parametrize(
    ("mode", "code", "said"),
    [
        ("fail", 2, "python stderr fail"),
        ("exit", 3, "python stderr exit"),
        ("raise", 1, "ValueError: runner broke"),
    ],
)
def test_a_failing_request_reports_like_a_fresh_process_and_the_worker_stays(
    runner_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    code: int,
    said: str,
) -> None:
    """A runner's own failure is its exit code and its output; the next call is warm."""
    warm_on(monkeypatch)
    _, before = call(tmp_path, "before", "ok")
    failed, _ = call(tmp_path, "bad", mode)
    _, after = call(tmp_path, "after", "ok")
    assert failed.returncode == code
    assert said in failed.stderr
    assert json.loads(before.read_text())["pid"] == json.loads(after.read_text())["pid"]


def test_a_worker_that_dies_runs_the_call_fresh_and_is_replaced(
    runner_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash (or the out-of-memory killer) costs that worker, not the call's answer."""
    warm_on(monkeypatch)
    _, before = call(tmp_path, "before", "ok")
    crashed, _ = call(tmp_path, "crash", "crash")
    _, after = call(tmp_path, "after", "ok")
    assert crashed.returncode == 9  # the fresh run of the same request crashed too
    assert json.loads(before.read_text())["pid"] != json.loads(after.read_text())["pid"]


def test_a_request_out_of_time_raises_and_the_next_call_gets_a_new_worker(
    runner_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timeout raises as subprocess.run would, and kills the stuck worker."""
    warm_on(monkeypatch)
    _, before = call(tmp_path, "before", "ok")
    with pytest.raises(subprocess.TimeoutExpired):
        call(tmp_path, "slow", "sleep", seconds=30, timeout=1.0)
    _, after = call(tmp_path, "after", "ok")
    assert json.loads(before.read_text())["pid"] != json.loads(after.read_text())["pid"]


def test_a_started_worker_is_the_one_that_serves(
    runner_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``start`` (the server at start-up) makes the worker the first call then uses."""
    warm_on(monkeypatch)
    _warm.start(RUNNER, ("json", "no_such_module_to_preload"))  # a bad preload is survived
    started = _warm._workers[RUNNER].proc.pid  # pyright: ignore[reportPrivateUsage]
    outcome, result = call(tmp_path, "a", "ok")
    assert outcome.returncode == 0
    assert json.loads(result.read_text())["pid"] == started
