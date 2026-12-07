"""A job's storage without keys, and the AWS spot interruption notice.

What these hold it to: a bucket handed without keys but with a region is
accepted and gives the run no key variables, so that Moonclip takes the
instance's role; without a region it is still refused. The spot watcher asks
the metadata service once at start with a short timeout and stays off when
nobody answers, and when a notice appears it stops the running job the way a
cancel does, so that the run writes its last checkpoint.
"""

import http.server
import threading
import time
import types

import pytest

import smith


class _Metadata(http.server.BaseHTTPRequestHandler):
    """An IMDSv2 that wants a session token and answers 404 until ``notice``
    is set, as the real one does while no interruption is planned."""

    notice = None
    requests: list = []

    def log_message(self, *_args):
        pass

    def do_PUT(self):
        type(self).requests.append(("PUT", self.path))
        if self.path != "/latest/api/token":
            self.send_error(404)
            return
        body = b"session-token"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        type(self).requests.append(("GET", self.path))
        if self.headers.get("X-aws-ec2-metadata-token") != "session-token":
            self.send_error(401)
            return
        if self.path != "/latest/meta-data/spot/instance-action" or type(self).notice is None:
            self.send_error(404)
            return
        body = type(self).notice.encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def imds(monkeypatch):
    _Metadata.notice = None
    _Metadata.requests = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Metadata)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("AWS_EC2_METADATA_SERVICE_ENDPOINT", "http://127.0.0.1:%d" % server.server_address[1])
    yield _Metadata
    server.shutdown()
    server.server_close()


def _wait(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_keyless_storage_with_a_region_is_a_bucket_without_keys():
    bucket = smith.Bucket.from_job({"type": "s3", "bucket": "runs-bucket", "prefix": "runs", "region": "eu-west-1"})
    assert bucket.access_key is None and bucket.secret_key is None
    environment = bucket.environment(bucket.prefix_of("abc"))
    assert environment["RAVEX_STORAGE_BUCKET"] == "runs-bucket"
    assert environment["RAVEX_STORAGE_PREFIX"] == "runs/abc"
    assert environment["RAVEX_STORAGE_REGION"] == "eu-west-1"
    assert "RAVEX_STORAGE_ENDPOINT" not in environment
    assert not [name for name in environment if name.startswith("MOONCLIP_S3_")]


def test_keyless_storage_without_a_region_is_refused():
    with pytest.raises(RuntimeError, match="without its keys"):
        smith.Bucket.from_job({"type": "s3", "bucket": "runs-bucket", "prefix": "runs"})


def test_half_a_pair_of_keys_is_still_refused():
    with pytest.raises(RuntimeError, match="without its keys"):
        smith.Bucket.from_job({"type": "s3", "bucket": "b", "region": "eu-west-1", "access_key": "only-one"})


def test_a_notice_calls_back_once(imds):
    heard = []
    watcher = smith.SpotWatcher(lambda: heard.append(1), poll_seconds=0.05)
    assert watcher.start() is True
    time.sleep(0.2)
    assert heard == []
    imds.notice = '{"action": "terminate", "time": "2026-11-02T10:00:00Z"}'
    assert _wait(lambda: heard)
    time.sleep(0.2)
    assert heard == [1]


def test_no_metadata_service_keeps_the_watcher_off_without_delay(monkeypatch):
    monkeypatch.setenv("AWS_EC2_METADATA_SERVICE_ENDPOINT", "http://127.0.0.1:9")
    watcher = smith.SpotWatcher(lambda: None)
    began = time.monotonic()
    assert watcher.start() is False
    assert time.monotonic() - began < 2.0
    assert watcher.thread is None


def test_the_probe_is_one_request_pair(imds):
    watcher = smith.SpotWatcher(lambda: None, poll_seconds=60)
    assert watcher.start() is True
    assert _wait(lambda: len(imds.requests) >= 2)
    assert imds.requests[:2] == [("PUT", "/latest/api/token"), ("GET", "/latest/meta-data/spot/instance-action")]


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


def test_a_notice_stops_the_running_job_through_stop():
    agent = _agent()
    agent.current, stopped = _running()
    agent.watch()
    assert stopped == []
    agent.reclaimed.set()
    agent.watch()
    assert len(stopped) == 1 and "reclaiming" in stopped[0]


def test_a_node_that_is_being_reclaimed_takes_no_job():
    agent = _agent()
    agent.reclaimed.set()
    assert agent.takes_jobs() is False


def test_a_notice_already_posted_at_the_probe_calls_back_and_needs_no_thread(imds):
    imds.notice = '{"action": "terminate", "time": "2026-11-02T10:00:00Z"}'
    heard = []
    watcher = smith.SpotWatcher(lambda: heard.append(1), poll_seconds=60)
    assert watcher.start() is True
    assert heard == [1] and watcher.thread is None


def test_run_starts_the_watcher_after_the_start_up_work(monkeypatch):
    agent = _agent()
    order = []
    monkeypatch.setattr(agent, "reconcile", lambda: order.append("reconcile"))
    monkeypatch.setattr(agent, "start_spot_watch", lambda: order.append("watch"))

    class _Stop(Exception):
        pass

    def stop(_seconds):
        raise _Stop

    monkeypatch.setattr(smith.time, "sleep", stop)
    with pytest.raises(_Stop):
        agent.run()
    assert order == ["reconcile", "watch"]



def test_a_reclaimed_agent_with_no_job_left_keeps_its_loop(monkeypatch):
    # Once the interrupted job is reported the agent has no job and takes
    # none: its loop goes on (heartbeats, logs, the rendezvous it may still
    # serve) until the machine goes, rather than asking after a job it has
    # not got and dying of it (found by the AWS bench, GPU-331).
    agent = _agent()
    agent.reclaimed.set()
    for name in ("reconcile", "start_spot_watch", "send_logs", "ship", "beat"):
        monkeypatch.setattr(agent, name, lambda: None)
    taken = []
    monkeypatch.setattr(agent, "take", lambda: taken.append(True))

    class _Stop(Exception):
        pass

    def stop(_seconds):
        raise _Stop

    monkeypatch.setattr(smith.time, "sleep", stop)
    with pytest.raises(_Stop):
        agent.run()
    assert agent.current is None and taken == []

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


def test_a_job_stopped_by_the_notice_is_reported_interrupted():
    assert _finished_by(smith.RECLAIMED) == [(smith.INTERRUPTED, "the provider reclaimed the machine")]


def test_a_cancelled_job_is_still_reported_failed_and_a_clean_exit_finished():
    assert _finished_by(smith.CANCELLED) == [("failed", "stopped on request")]
    assert _finished_by(None) == [("finished", None)]


def test_a_backend_that_refuses_interrupted_is_told_failed_instead(monkeypatch):
    agent = _agent()
    sent = []

    def report(job_id, state, message=None, run_id=None):
        sent.append(state)
        if state == smith.INTERRUPTED:
            raise smith.Refusal("PATCH /api/jobs/1: 400 state 'interrupted' is not one an agent reports", 400)
        return {}

    monkeypatch.setattr(agent, "report", report)
    agent._report_until_heard(1, smith.INTERRUPTED, "m", "r")
    assert sent == [smith.INTERRUPTED, "failed"]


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


def test_a_validation_refusal_422_also_falls_back_to_failed(monkeypatch):
    agent = _agent()
    sent = []

    def report(job_id, state, message=None, run_id=None):
        sent.append(state)
        if state == smith.INTERRUPTED:
            raise smith.Refusal("PATCH /api/jobs/1: 422 unprocessable", 422)
        return {}

    monkeypatch.setattr(agent, "report", report)
    agent._report_until_heard(1, smith.INTERRUPTED, "m", "r")
    assert sent == [smith.INTERRUPTED, "failed"]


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
        stop_requested_at=None, stop_reason=None, kill=lambda: killed.append(True),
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
