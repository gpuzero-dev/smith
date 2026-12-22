"""A folder of the job's bucket, mounted for the job.

What these hold it to: only the job's own folder is mounted, with the keys
in the mount's environment and never on its command line; a mount that would
land outside its place, or on a machine that cannot make one, is refused in
a sentence; and what the job wrote is known to be in the bucket before the
job is said finished. The mount tool answers 0 to the job and to the unmount
even when the bucket took nothing, so every file is synced first, and any
error there fails the job.

The tool here is a stand-in, a script that stays up while its mount does: no
FUSE and no bucket are needed.
"""

import errno
import os
import subprocess
import sys
import threading
import time
import types

import pytest

import smith
from made import RUNTIMES, TEMPLATE, made

STORAGE = {"type": "s3", "bucket": "b", "prefix": "team", "endpoint": "http://127.0.0.1:1", "region": "auto",
           "access_key": "KEY", "secret_key": "SECRET", "session_token": "TOKEN"}
MOUNT = {"prefix": "data", "path": "/data", "folder": "tokens"}
posix = pytest.mark.skipif(os.name == "nt", reason="the mount is Linux's")


def test_the_mount_is_the_jobs_folder_of_its_bucket():
    bucket = smith.Bucket.from_job(STORAGE)
    command, env = smith.mount_command(bucket, smith.Mount("data", "/data", "tokens"), (10001, 10001))
    assert "b:team/data" in command and command[-1] == "/data"
    assert not any(key in part for part in command for key in ("KEY", "SECRET", "TOKEN"))
    assert (env["AWS_ACCESS_KEY_ID"], env["AWS_SECRET_ACCESS_KEY"], env["AWS_SESSION_TOKEN"]) == (
        "KEY", "SECRET", "TOKEN")
    # The files are the job's, and the process is not: the job cannot kill it.
    assert command[command.index("--uid") + 1] == "10001" and command[command.index("--setuid") + 1] == "0"


def test_the_mount_is_given_nothing_else_of_the_agents(monkeypatch):
    monkeypatch.setenv("SMITH_TOKEN", "agent-token")
    _command, env = smith.mount_command(smith.Bucket.from_job(STORAGE), smith.Mount("data", "/data", ""), (1, 1))
    assert "agent-token" not in env.values()


@posix
@pytest.mark.parametrize("bad", [
    {"path": "data"}, {"path": "/"}, {"path": "/etc"}, {"path": "/a/b"}, {"path": "/.."}, {"folder": "../x"},
    {"folder": "/x"}, {"prefix": "a/../b"}, {"prefix": ""}, {"prefix": "-o"},
])
def test_a_mount_outside_its_place_is_refused(bad):
    with pytest.raises(RuntimeError):
        smith.Mount.from_job(dict(MOUNT, **bad))


def test_a_bucket_that_reads_as_an_option_is_not_mounted():
    with pytest.raises(RuntimeError, match="not a folder"):
        smith.mount_command(smith.Bucket.from_job(dict(STORAGE, bucket="--log-file")),
                            smith.Mount("data", "/data", ""), (1, 1))


def _config(tmp_path, **more):
    script = tmp_path / "scripts" / "job.py"
    script.parent.mkdir(exist_ok=True)
    script.write_text("import time\ntime.sleep(300)\n")
    made(tmp_path / "runs")
    return smith.Config(backend="http://127.0.0.1:1", name="n", hardware="h", runs=str(tmp_path / "runs"),
                        python=sys.executable, scripts={"job": str(script)}, **dict(RUNTIMES, **more))


def _job(**more):
    return dict({"id": 1, "script": "job", "mode": "fresh", "name": "n", "run_ref": "r-001", "params": {},
                 "template": TEMPLATE}, **more)


@posix
def test_a_job_with_a_mount_and_no_storage_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="brought no bucket"):
        smith.Running(_job(mount=MOUNT), _config(tmp_path))


@posix
def test_a_mount_needs_a_job_user_that_cannot_read_its_keys(tmp_path):
    with pytest.raises(RuntimeError, match="SMITH_JOB_USER"):
        smith.Running(_job(mount=MOUNT, storage=STORAGE), _config(tmp_path))


@pytest.fixture
def tool(tmp_path, monkeypatch):
    """The stand-in: ``tigrisfs`` is up while the file ``up`` is there, and
    ``fusermount3 -u`` takes it away."""
    folder = tmp_path / "bin"
    folder.mkdir()
    up = tmp_path / "up"
    (folder / "tigrisfs").write_text("#!/bin/sh\ntouch %s\nwhile [ -e %s ]; do sleep 0.05; done\n" % (up, up))
    (folder / "fusermount3").write_text("#!/bin/sh\nrm %s\n" % up)
    for name in ("tigrisfs", "fusermount3"):
        (folder / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(folder) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(smith, "FUSE_DEVICE", str(folder))
    monkeypatch.setattr(smith.os.path, "ismount", lambda _path: up.exists())
    return types.SimpleNamespace(folder=folder, up=up, data=tmp_path / "data", log=str(tmp_path / "mount.log"))


def _mounted(tool):
    return smith.Mounted(smith.Bucket.from_job(STORAGE), smith.Mount("data", str(tool.data), ""), (1, 1), tool.log)


@posix
def test_a_machine_that_cannot_mount_says_what_it_lacks(tool, monkeypatch):
    monkeypatch.setattr(smith, "FUSE_DEVICE", "/dev/no-such-fuse")
    with pytest.raises(RuntimeError, match="this machine cannot mount.*no /dev/no-such-fuse"):
        _mounted(tool)
    monkeypatch.setenv("PATH", "/nowhere")
    with pytest.raises(RuntimeError, match="this machine cannot mount.*no tigrisfs"):
        _mounted(tool)


@posix
def test_a_mount_that_never_comes_up_fails_the_job_saying_so(tool, monkeypatch):
    (tool.folder / "tigrisfs").write_text("#!/bin/sh\necho 'status code: 403'\nexit 1\n")
    with pytest.raises(RuntimeError, match="(?s)did not come up.*status code: 403"):
        _mounted(tool)
    # One that hangs is given up, and not left behind.
    (tool.folder / "tigrisfs").write_text("#!/bin/sh\nexec sleep 300\n")
    monkeypatch.setattr(smith, "MOUNT_SECONDS", 0.3)
    started = []
    real = subprocess.Popen
    monkeypatch.setattr(smith.subprocess, "Popen", lambda *a, **k: started.append(real(*a, **k)) or started[-1])
    with pytest.raises(RuntimeError, match="did not come up"):
        _mounted(tool)
    assert started[0].poll() is not None


@posix
@pytest.mark.skipif(not os.path.isdir("/proc"), reason="which file a descriptor is comes from /proc")
def test_every_file_the_job_wrote_is_synced_before_the_unmount(tool, tmp_path, monkeypatch):
    data = tool.data
    (data / "old").mkdir(parents=True)
    for name in ("untouched", "appended", "moved"):
        (data / "old" / name).write_text(name)
    outside = tmp_path / "outside"
    outside.write_text("not the job's")
    mounted = _mounted(tool)
    (data / "new" / "deep").mkdir(parents=True)
    (data / "new" / "deep" / "a").write_text("a")
    (data / "b.tmp").write_text("b")
    (data / "b.tmp").rename(data / "b")
    # Its content and its time are the old ones: only its name is new.
    (data / "old" / "moved").rename(data / "new" / "moved")
    with open(data / "old" / "appended", "a") as handle:
        handle.write("more")
    (data / "link").symlink_to(outside)
    (data / "folder-link").symlink_to(tmp_path)
    synced = []

    def fsync(descriptor):
        assert tool.up.exists(), "synced after the unmount"
        synced.append(os.path.relpath(os.readlink("/proc/self/fd/%d" % descriptor), data))

    monkeypatch.setattr(smith.os, "fsync", fsync)
    assert mounted.close(10) is None
    assert sorted(synced) == ["b", "new/deep/a", "new/moved", "old/appended"]
    assert not tool.up.exists() and mounted.process.poll() == 0


@posix
def test_a_file_that_did_not_reach_the_bucket_fails_the_job(tool, monkeypatch):
    mounted = _mounted(tool)
    (tool.data / "lost.bin").write_text("x")

    def fsync(_descriptor):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(smith.os, "fsync", fsync)
    problem = mounted.close(10)
    assert "lost.bin" in problem and "Input/output error" in problem
    # Unmounted all the same: the next job finds its place free.
    assert not tool.up.exists() and mounted.process.poll() is not None


@posix
def test_a_file_removed_that_is_still_in_the_bucket_is_said(tool):
    """The tool drops a removal the bucket did not take, and no file is left
    to sync: the folder is looked at again, through a mount of its own."""
    tool.data.mkdir()
    (tool.data / "gone").write_text("x")
    mounted = _mounted(tool)
    (tool.data / "gone").unlink()
    assert mounted.close(10) is None
    mounted = _mounted(tool)
    mounted.before = {str(tool.data / "back"): (1, 1)}
    # A file of its own: the shell of the first mount still reads the old one.
    (tool.folder / "next").write_text("#!/bin/sh\necho x > %s\n%s" % (
        tool.data / "back", (tool.folder / "tigrisfs").read_text()))
    (tool.folder / "next").chmod(0o755)
    (tool.folder / "next").rename(tool.folder / "tigrisfs")
    assert "back" in mounted.close(10)
    assert not tool.up.exists()


@posix
def test_a_mount_that_ended_by_itself_is_a_failure(tool):
    mounted = _mounted(tool)
    tool.up.unlink()
    mounted.process.wait(10)
    assert "ended by itself" in mounted.close(10)


@posix
def test_an_unmount_that_hangs_is_given_up(tool):
    (tool.folder / "fusermount3").write_text("#!/bin/sh\necho 'target is busy' >&2\nexit 1\n")
    mounted = _mounted(tool)
    since = time.monotonic()
    assert "target is busy" in mounted.close(0.5)
    assert time.monotonic() - since < 10 and mounted.process.poll() is not None


def _agent():
    return smith.Agent(smith.Config(backend="http://127.0.0.1:1", name="n", hardware="h", runs="r", python="p"))


def _ended(problem, code=0, stopped=False):
    """What is done and reported when a job with a mount ends."""
    done = []
    agent = _agent()
    agent.current = types.SimpleNamespace(
        id=7, run_id="abc", mount=object(), process=types.SimpleNamespace(poll=lambda: code),
        stop_requested_at=time.monotonic() if stopped else None, stop_reason=smith.CANCELLED,
        serve_when_ready=lambda: None, kill=lambda: done.append("kill"), close=lambda: None, fault=lambda: None,
        rendezvous=None, outputs=[], tail=lambda: "Traceback", python=lambda: None, mid_push=None,
        push_caches=lambda _config: None, unmount=lambda: done.append("unmount") or problem,
    )
    agent.beat = lambda: None
    agent._report_until_heard = lambda _id, state, message, _run: done.append((state, message))
    agent.watch()
    return done


def test_a_finished_job_is_reported_after_its_unmount():
    assert _ended(None) == ["kill", "unmount", ("finished", None)]


def test_a_failed_unmount_fails_the_job():
    assert _ended("data/x did not reach the bucket") == [
        "kill", "unmount", ("failed", "data/x did not reach the bucket")]


def test_a_job_that_failed_or_was_stopped_keeps_its_own_reason():
    assert _ended("lost x", code=3)[-1] == ("failed", "exit code 3\nTraceback\nlost x")
    assert _ended("lost x", code=143, stopped=True)[-1] == ("failed", "stopped on request\nlost x")
    assert _ended(None, code=3)[-1] == ("failed", "exit code 3\nTraceback")


def test_the_agent_is_heard_while_a_long_unmount_goes_on(monkeypatch):
    """The last files of a job can take minutes to reach the bucket, and a
    node silent for that long is one a backend gives back."""
    monkeypatch.setattr(smith, "POLL_SECONDS", 0.01)
    agent = _agent()
    heard = threading.Event()
    agent.beat = heard.set
    running = types.SimpleNamespace(mount=object(), unmount=lambda: None if heard.wait(10) else "never heard")
    assert agent._unmount(running) is None


def test_the_second_to_ask_for_the_unmount_waits_for_the_first():
    """A SIGTERM while a job is being unmounted asks again: the answer is
    the first one's, not a second unmount nor a None before it is over."""
    closed = []
    running = smith.Running.__new__(smith.Running)
    running._unmounting, running.unmount_problem, running.rendezvous = threading.Lock(), None, None
    running.identity, running.stop_requested_at, running.hidden, running.id = None, None, {"K": "SECRET"}, 7
    running.mounted = types.SimpleNamespace(close=lambda _s: closed.append(1) or time.sleep(0.2) or "lost SECRET")
    first = threading.Thread(target=running.unmount)
    first.start()
    while not closed:
        time.sleep(0.01)
    problem = running.unmount()
    first.join()
    assert closed == [1] and problem.endswith("lost [secret K]")


@posix
def test_a_job_that_ignores_the_stop_is_killed_at_the_configured_grace(tmp_path):
    config = _config(tmp_path, stop_grace=0.5)
    ready = tmp_path / "ready"
    (tmp_path / "scripts" / "job.py").write_text(
        "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "open(%r, 'w').close()\ntime.sleep(300)\n" % str(ready))
    running = smith.Running(_job(), config)
    deadline = time.monotonic() + 60
    while not ready.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    ended = []
    running.mount = object()
    running.unmount = lambda: ended.append(running.process.poll())
    agent = _agent()
    agent.beat = lambda: None
    agent.current = running
    since = time.monotonic()
    agent.stop_job(smith.CANCELLED)
    assert time.monotonic() - since < 30
    assert ended == [-9], "unmounted before the job was dead"
