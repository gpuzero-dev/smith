"""How a job that was stopped is reported: a stop as failed, a machine
stopped as ``interrupted``, and a backend that is failing for a moment is
told again.
"""

import time
import types

import pytest

import smith


def _agent():
    config = smith.Config(backend="http://127.0.0.1:1", name="n", hardware="h", runs="r", python="p", scripts={})
    return smith.Agent(config)


def _running():
    stopped = []
    running = types.SimpleNamespace(
        id=7,
        run_id="abc",
        process=types.SimpleNamespace(poll=lambda: None),
        stop_requested_at=None,
        last_report=time.monotonic(),
        stop_reason=None,
        push_while_running=lambda _config: None,
        serve_when_ready=lambda: None,
        fault=lambda: None,
        python=lambda: "python", job_token="gzjt_seven", mid_push=None,
    )

    def stop(reason="cancelled by the backend"):
        running.stop_requested_at = time.monotonic()
        running.stop_reason = reason
        stopped.append(reason)

    running.stop = stop
    return running, stopped


def _finished_by(stop_reason):
    agent = _agent()
    running, _stopped = _running()
    running.process = types.SimpleNamespace(poll=lambda: 0)
    running.stop_requested_at = time.monotonic() if stop_reason else None
    running.stop_reason = stop_reason or smith.CANCELLED
    running.close = lambda: None
    running.kill = lambda: None
    running.rendezvous = None
    running.outputs = []
    running.store = "store"
    running.push_caches = lambda _config: None
    agent.current = running
    agent.send_logs = lambda: None
    heard = []
    agent._report_until_heard = lambda *args: heard.append(args[1:3])
    agent.watch()
    return heard


def test_a_cancelled_job_is_still_reported_failed_and_a_clean_exit_finished():
    assert _finished_by(smith.CANCELLED) == [("failed", "stopped on request")]
    assert _finished_by(None) == [("finished", None)]


def test_a_backend_failing_for_a_moment_is_told_interrupted_again(monkeypatch):
    agent = _agent()
    sent = []

    def report(job_id, state, message=None, run_id=None):
        sent.append(state)
        if len(sent) == 1:
            raise smith.Refusal("PATCH /api/jobs/1: 503 deploying", 503)
        return {}

    monkeypatch.setattr(agent, "report", report)
    monkeypatch.setattr(smith.time, "sleep", lambda _s: None)
    agent._report_until_heard(1, smith.INTERRUPTED, "m", "r")
    assert sent == [smith.INTERRUPTED, smith.INTERRUPTED]


def test_a_refused_interrupted_is_not_turned_into_failed(monkeypatch):
    """The backend takes `interrupted`; a refusal of it is raised like any
    other 4xx, not reported again as a failure (GPU-619)."""
    agent = _agent()
    sent = []

    def report(job_id, state, message=None, run_id=None):
        sent.append(state)
        raise smith.Refusal("PATCH /api/jobs/1: 422 unprocessable", 422)

    monkeypatch.setattr(agent, "report", report)
    with pytest.raises(smith.Refusal):
        agent._report_until_heard(1, smith.INTERRUPTED, "m", "r")
    assert sent == [smith.INTERRUPTED]


def test_the_launcher_leaves_sigterm_to_the_script(tmp_path):
    """A stop is a SIGTERM on Linux, and the launcher no longer turns it into
    an exception: a run's own handler - Ravex's - is the one that has to take
    it, so that it stops at a step boundary and saves (GPU-294). Turned into
    `KeyboardInterrupt` here, Ravex found a handler already in place, stood
    its own down, and the interrupt could land half way through a step."""
    import signal
    import subprocess
    import sys

    script = tmp_path / "script.py"
    script.write_text(
        "import signal\n"
        "print(signal.getsignal(signal.SIGTERM) is signal.SIG_DFL)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", smith._LAUNCHER, str(script)],
        capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "True"
    if hasattr(signal, "SIGBREAK"):
        # On Windows a stop is CTRL_BREAK, still turned into an interrupt.
        assert "SIGBREAK" in smith._LAUNCHER


def test_a_stopped_job_gets_minutes_for_its_final_checkpoint_then_is_killed(monkeypatch):
    # GPU-509: a 9 GB final checkpoint needs minutes to reach the bucket, and
    # a kill after 60 s left the run without it.
    killed = []
    job = types.SimpleNamespace(
        id=7, process=types.SimpleNamespace(poll=lambda: None, pid=1),
        stop_requested_at=None, stop_reason=None, stop_grace=smith.STOP_GRACE_SECONDS, kill=lambda: killed.append(True),
    )
    monkeypatch.setattr(smith.os, "killpg", lambda *_args: None, raising=False)
    monkeypatch.setattr(smith.os, "kill", lambda *_args: None)
    now = [1000.0]
    monkeypatch.setattr(smith.time, "monotonic", lambda: now[0])
    smith.Running.stop(job)
    now[0] += 10 * 60
    smith.Running.stop(job)
    assert killed == [], "a job still saving was killed before its grace was over"
    now[0] += smith.STOP_GRACE_SECONDS
    smith.Running.stop(job)
    assert killed == [True]


@pytest.mark.parametrize("status", [404, 410])
def test_a_job_the_backend_no_longer_has_is_stopped(monkeypatch, status):
    """GPU-619: the running report refused with a 404 went up to the loop,
    which logged it every few seconds while the job kept the GPU to its end."""
    agent = _agent()
    agent.current, stopped = _running()
    agent.current.last_report = 0.0

    def refused(*_args, **_kwargs):
        raise smith.Refusal("PATCH /api/jobs/7: %d" % status, status)

    monkeypatch.setattr(agent, "report", refused)
    agent.watch()
    assert stopped == ["cancelled by the backend"]


def test_another_refusal_of_the_running_report_is_not_a_cancel(monkeypatch):
    agent = _agent()
    agent.current, stopped = _running()
    agent.current.last_report = 0.0
    monkeypatch.setattr(agent, "report", lambda *_a, **_k: (_ for _ in ()).throw(smith.Refusal("x: 403", 403)))
    with pytest.raises(smith.Refusal):
        agent.watch()
    assert stopped == []


def test_after_a_sigterm_the_job_s_last_lines_and_end_are_sent_once(monkeypatch):
    """GPU-619: the agent stopped its job and exited, and the backend showed
    the run as going until its reaper found the node gone."""
    agent = _agent()
    agent.current, _stopped = _running()
    output = types.SimpleNamespace(done=False)
    agent.current.outputs = [output]
    sent, reported = [], []
    monkeypatch.setattr(agent, "send_logs", lambda: sent.append(output.done))

    def report(*args):
        reported.append(args)
        raise smith.Unreachable("down")

    monkeypatch.setattr(agent, "report", report)
    agent.tell_stopped()
    assert sent == [True]
    assert reported == [(7, smith.INTERRUPTED, "the machine running it was stopped", "abc")]
    assert agent.current is None
