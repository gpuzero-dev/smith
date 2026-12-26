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
import shutil
import signal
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
    process = mounted.process
    assert mounted.close(10) is None
    assert sorted(synced) == ["b", "new/deep/a", "new/moved", "old/appended"]
    # It ended by itself, with all it had to upload: it was not killed.
    assert not tool.up.exists() and process.poll() == 0


@posix
def test_what_a_script_writes_where_it_runs_is_kept(tool, tmp_path):
    """The script names no folder: what it made or changed is found."""
    tree, work = tmp_path / "tree", tmp_path / "work"
    (tree / "src").mkdir(parents=True)
    for name in ("prepare.py", "src/vocab.txt", "src/same.txt"):
        (tree / name).write_text("as it was")
        os.utime(tree / name, (1, 1))
    shutil.copytree(tree, work)
    (work / "data" / "deep").mkdir(parents=True)
    (work / "data" / "deep" / "input.txt").write_text("made")
    (work / "src" / "vocab.txt").write_text("changed!!")
    (work / "elsewhere").symlink_to(tmp_path / "nowhere")
    for hidden in (".git", "__pycache__"):
        (work / hidden).mkdir()
        (work / hidden / "x").write_text("not a result")
    mounted = _mounted(tool)
    assert mounted.keep(str(tree), str(work), "tokens", None, 10) == 2
    kept = {str(path.relative_to(tool.data / "tokens")): path.read_text()
            for path in (tool.data / "tokens").rglob("*") if path.is_file()}
    assert kept == {"data/deep/input.txt": "made", "src/vocab.txt": "changed!!"}
    assert mounted.close(10) is None


@posix
def test_a_copy_that_fails_says_why(tool, tmp_path):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "a").write_text("a")
    mounted = _mounted(tool)
    (tool.data / "tokens").write_text("a file where the folder should be")
    with pytest.raises(RuntimeError, match="could not be copied there: .*Error"):
        mounted.keep(str(tmp_path / "tree"), str(tmp_path / "work"), "tokens", None, 10)
    mounted.close(10)


@pytest.mark.parametrize("code, stopped, kept", [(0, None, True), (1, None, False), (0, 1.0, False)])
def test_only_a_script_that_ended_well_has_its_files_kept(code, stopped, kept):
    running = smith.Running.__new__(smith.Running)
    running.id, running.identity, running.job_dir, running.stop_requested_at = 7, (1, 1), "job", stopped
    running.code, running.mount = {"root": "code", "commit": "abc"}, smith.Mount("data", "/data", "tokens")
    running.process, asked = types.SimpleNamespace(poll=lambda: code), []
    running.mounted = types.SimpleNamespace(keep=lambda *given: asked.append(given) or 1)
    assert running._keep_files() is None
    assert asked == ([(os.path.join("code", "abc"), os.path.join("job", "work"), "tokens", (1, 1),
                       smith.KEEP_SECONDS)] if kept else [])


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
        push_caches=lambda _config: None, unmount=lambda: done.append("unmount") or problem, hurry=lambda: None,
    )
    agent.beat = lambda: None
    agent._report_until_heard = lambda _id, state, message, _run, _model=None: done.append((state, message))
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
    agent.report = lambda *_args, **_kwargs: {}
    running = types.SimpleNamespace(id=7, run_id="abc", mount=object(), hurry=lambda: None,
                                    unmount=lambda: None if heard.wait(10) else "never heard")
    assert agent._unmount(running) is None


def test_the_second_to_ask_for_the_unmount_waits_for_the_first():
    """A SIGTERM while a job is being unmounted asks again: the answer is
    the first one's, not a second unmount nor a None before it is over."""
    closed = []
    running = smith.Running.__new__(smith.Running)
    running._unmounting, running.unmount_problem, running.rendezvous = threading.Lock(), None, None
    running.identity, running.stop_requested_at, running.hidden, running.id = None, None, {"K": "SECRET"}, 7
    running.unmounted = False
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
    running.hurry = lambda: None
    running.unmount = lambda: ended.append(running.process.poll())
    agent = _agent()
    agent.beat = lambda: None
    agent.current = running
    since = time.monotonic()
    agent.stop_job(smith.CANCELLED)
    assert time.monotonic() - since < 30
    assert ended == [-9], "unmounted before the job was dead"


@posix
def test_the_folder_is_made_without_the_agents_environment(tool, monkeypatch):
    """Made as the job's user, whose other processes can read its environment."""
    monkeypatch.setenv("SMITH_TOKEN", "agent-token")
    made_with = []
    real = subprocess.run
    monkeypatch.setattr(smith.subprocess, "run", lambda command, **kwargs: made_with.append(
        kwargs.get("env")) if command[0] == "mkdir" else real(command, **kwargs))
    mounted = smith.Mounted(smith.Bucket.from_job(STORAGE), smith.Mount("data", str(tool.data), "tokens"), (1, 1),
                            tool.log)
    assert [sorted(env) for env in made_with] == [["PATH"]]
    mounted.close(10)


@posix
def test_the_look_at_what_was_removed_is_within_the_time_given(tool, monkeypatch):
    """A second mount that hangs had 30 seconds of its own after the limit,
    which the machine being taken away does not wait."""
    tool.data.mkdir()
    (tool.data / "gone").write_text("x")
    mounted = _mounted(tool)
    (tool.data / "gone").unlink()
    (tool.folder / "next").write_text("#!/bin/sh\nexec sleep 300\n")
    (tool.folder / "next").chmod(0o755)
    (tool.folder / "next").rename(tool.folder / "tigrisfs")
    since = time.monotonic()
    assert "did not come up" in mounted.close(2)
    assert time.monotonic() - since < 5 and mounted.process.poll() is not None


@posix
@pytest.mark.parametrize("gone", [False, True])
def test_a_stop_brings_the_end_of_an_unmount_forward(tool, gone):
    (tool.folder / "fusermount3").write_text("#!/bin/sh\nexit 1\n")
    tool.data.mkdir()
    (tool.data / "gone").write_text("x")
    mounted = _mounted(tool)
    if gone:
        (tool.data / "gone").unlink()
    threading.Timer(0.3, lambda: mounted.hurry(0.5)).start()
    since = time.monotonic()
    assert mounted.close(600)
    assert time.monotonic() - since < 10 and mounted.process.poll() is not None


def test_processes_that_survive_the_kill_are_said(monkeypatch):
    """What still holds a file can still write it, after it was synced."""
    running = smith.Running.__new__(smith.Running)
    running._unmounting, running.unmount_problem, running.rendezvous = threading.Lock(), None, None
    running.identity, running.stop_requested_at, running.hidden, running.id = (1, 1), None, {}, 7
    running.unmounted = False
    running.mounted = types.SimpleNamespace(close=lambda _s: None)
    monkeypatch.setattr(smith, "KILL_SECONDS", 0.0)
    monkeypatch.setattr(smith, "kill_user", lambda *_args: False)
    assert "could not be killed" in running.unmount()


def _starting(monkeypatch, start, answer=None):
    """An agent given a job with a mount, whose start is ``start(stop)``."""
    agent = _agent()
    said, beats = [], []

    def call(method, path, body=None):
        if path.endswith("/claim"):
            return {"id": 7, "mount": MOUNT}
        if path.endswith("/heartbeat"):
            beats.append(body["job_id"])
        else:
            said.append((body["state"], body.get("message")))
            return answer or {}

    monkeypatch.setattr(agent.backend, "call", call)
    monkeypatch.setattr(smith, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(smith, "Running", lambda _job, _config, stop: start(stop))
    return agent, said, beats


def test_the_job_is_named_while_its_folder_is_being_mounted(monkeypatch):
    """A big folder takes minutes to list, and a job claimed and never named
    is one a backend hands to somebody else."""
    ready = threading.Event()

    def start(_stop):
        assert ready.wait(10)
        raise RuntimeError("no")

    agent, said, beats = _starting(monkeypatch, start)
    real = agent.beat
    agent.beat = lambda: (real(), len(beats) >= 3 and ready.set())
    agent.take()
    assert set(beats) == {7} and said[0] == ("running", None)
    assert said[-1][0] == "failed" and agent.holding() is None


def test_a_cancel_is_heard_while_the_folder_is_being_mounted(monkeypatch):
    def start(stop):
        assert stop.wait(10), "the cancel was not heard"
        raise RuntimeError("the mount was ended")

    agent, said, _beats = _starting(monkeypatch, start, {"state": "cancelled"})
    agent.take()
    assert said[-1] == ("failed", "stopped on request") and agent.current is None


def test_a_job_whose_machine_is_stopped_while_mounting_is_said_interrupted(monkeypatch):
    ended = []

    def start(stop):
        assert stop.wait(10), "the mount was left there"
        ended.append(1)
        raise RuntimeError("the mount was ended")

    agent, said, _beats = _starting(monkeypatch, start)

    def beat():
        agent.beat = lambda: None
        raise smith.Terminated()

    agent.beat = beat
    with pytest.raises(smith.Terminated):
        agent.take()
    assert ended == [1], "it did not wait for the mount to be cleaned up"
    agent.stop_job(smith.CANCELLED)
    del said[:]
    agent.tell_stopped()
    assert said == [("interrupted", "the machine running it was stopped")]


@posix
def test_a_mount_that_is_abandoned_is_cleaned_up_at_once(tool):
    (tool.folder / "tigrisfs").write_text("#!/bin/sh\nexec sleep 300\n")
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    since = time.monotonic()
    with pytest.raises(RuntimeError):
        smith.Mounted(smith.Bucket.from_job(STORAGE), smith.Mount("data", str(tool.data), ""), (1, 1), tool.log, stop)
    assert time.monotonic() - since < 5


@pytest.mark.parametrize("code, problem, said", [
    (0, None, ("finished", None)),
    (0, "lost x", ("failed", "lost x")),
    (3, None, ("failed", "exit code 3\nTraceback")),
])
def test_a_stop_during_the_unmount_reports_how_the_job_really_ended(monkeypatch, code, problem, said):
    """The job had ended by itself: said interrupted, one whose files are all
    saved would be run again."""
    monkeypatch.setattr(smith, "POLL_SECONDS", 0.01)
    agent = _agent()
    hurried = threading.Event()
    agent.current = types.SimpleNamespace(
        id=7, run_id="abc", mount=object(), process=types.SimpleNamespace(poll=lambda: code),
        stop_requested_at=None, serve_when_ready=lambda: None, kill=lambda: None, close=lambda: None,
        fault=lambda: None, rendezvous=None, outputs=[], tail=lambda: "Traceback", hurry=hurried.set,
        stop=lambda _reason: pytest.fail("a job that is over was stopped"),
        unmount=lambda: problem if hurried.wait(10) else "its time was not cut short")

    def beat():
        agent.beat = lambda: None
        raise smith.Terminated()

    agent.beat = beat
    with pytest.raises(smith.Terminated):
        agent.watch()
    reported = []
    agent.report = lambda _id, state, message, _run: reported.append((state, message))
    agent.stop_job(smith.CANCELLED)
    agent.tell_stopped()
    assert reported == [said]


def test_an_end_that_was_being_reported_is_said_once_more_at_a_stop():
    agent = _agent()

    def report(*_args):
        raise smith.Terminated()

    agent.report = report
    with pytest.raises(smith.Terminated):
        agent._report_until_heard(7, "finished", None, "abc")
    reported = []
    agent.report = lambda *args: reported.append(args)
    agent.stop_job(smith.CANCELLED)
    agent.tell_stopped()
    assert reported == [(7, "finished", None, "abc")]


def test_a_job_the_kill_cannot_end_is_freed_from_its_mount(monkeypatch):
    """A process waiting for the bucket does not die before it is answered,
    and with the bucket out of reach that is never: the tool goes, and with
    it the wait."""
    now = [1000.0]
    monkeypatch.setattr(smith.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(smith.os, "killpg", lambda *_args: None, raising=False)
    monkeypatch.setattr(smith.os, "kill", lambda *_args: None)
    done = []
    job = types.SimpleNamespace(
        id=7, process=types.SimpleNamespace(poll=lambda: None, pid=1), stop_requested_at=None, stop_reason=None,
        stop_grace=5.0, kill=lambda: done.append("kill"),
        mounted=types.SimpleNamespace(release=lambda: done.append("release")))
    smith.Running.stop(job)
    now[0] += 6
    smith.Running.stop(job)
    assert done == ["kill"], "a job is given time to die with its last upload"
    now[0] += smith.KILL_SECONDS
    smith.Running.stop(job)
    assert done == ["kill", "kill", "release"]


@posix
def test_a_mount_ended_to_free_its_job_is_said(tool):
    mounted = _mounted(tool)
    mounted.release()
    assert "did not answer" in mounted.close(10)


@pytest.fixture
def sigterm():
    """A real SIGTERM, handled as ``main`` does, sent to this process: an
    exception a signal raises inside ``Thread.join`` leaves Python 3.11 and
    3.12 taking a live thread for one that ended."""
    def terminated(_signal, _frame):
        raise smith.Terminated()

    before = signal.signal(signal.SIGTERM, terminated)
    yield lambda after: threading.Timer(after, os.kill, (os.getpid(), signal.SIGTERM)).start()
    signal.signal(signal.SIGTERM, before)


@posix
def test_a_real_sigterm_while_mounting_waits_for_the_cleanup(monkeypatch, sigterm):
    cleaned = []

    def start(stop):
        assert stop.wait(10)
        time.sleep(0.5)
        cleaned.append(1)
        raise RuntimeError("the mount was ended")

    agent, _said, _beats = _starting(monkeypatch, start)
    monkeypatch.setattr(smith, "POLL_SECONDS", 5.0)
    sigterm(0.3)
    with pytest.raises(smith.Terminated):
        agent.take()
    assert cleaned == [1], "it left before the mount was cleaned up"
    assert agent.starting == 7


@posix
def test_a_real_sigterm_while_unmounting_waits_for_the_end_of_it(sigterm):
    agent = _agent()
    hurried, ended = threading.Event(), []

    def unmount():
        assert hurried.wait(10)
        time.sleep(0.5)
        ended.append(1)

    running = types.SimpleNamespace(id=7, run_id="abc", mount=object(), hurry=hurried.set, unmount=unmount)
    sigterm(0.3)
    with pytest.raises(smith.Terminated):
        agent._unmount(running)
    assert ended == [1], "it left before the folder was unmounted"


@pytest.mark.parametrize("started", [True, False])
def test_a_stop_as_the_mount_begins_gives_it_up_too(monkeypatch, started):
    cleaned = []

    def start(stop):
        assert stop.wait(10)
        time.sleep(0.3)
        cleaned.append(1)
        raise RuntimeError("the mount was ended")

    agent, _said, _beats = _starting(monkeypatch, start)
    real = threading.Thread.start

    def begin(thread):
        monkeypatch.setattr(threading.Thread, "start", real)
        if started:
            real(thread)
        raise smith.Terminated()

    monkeypatch.setattr(threading.Thread, "start", begin)
    with pytest.raises(smith.Terminated):
        agent.take()
    assert cleaned == ([1] if started else [])


@pytest.mark.parametrize("starts, said", [(True, "finished"), (False, "interrupted")])
def test_a_stop_just_before_the_end_is_reported_does_not_lose_it(monkeypatch, starts, said):
    agent = _agent()
    running = types.SimpleNamespace(
        id=7, run_id="abc", mount=None, process=types.SimpleNamespace(poll=lambda: 0), stop_requested_at=None,
        serve_when_ready=lambda: None, kill=lambda: None, close=lambda: None, fault=lambda: None, rendezvous=None,
        outputs=[])

    def told(*_args):
        raise smith.Terminated()

    agent._report_until_heard = told
    if starts:
        agent.current = running
    else:
        monkeypatch.setattr(agent.backend, "call", lambda *_args: {"id": 7})
        monkeypatch.setattr(smith, "Running", lambda *_args: (_ for _ in ()).throw(RuntimeError("no")))
    with pytest.raises(smith.Terminated):
        agent.watch() if starts else agent.take()
    reported = []
    agent.report = lambda _id, state, *_args: reported.append((_id, state))
    agent.stop_job(smith.CANCELLED)
    agent.tell_stopped()
    assert reported == [(7, said)]
