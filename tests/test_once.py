"""An agent that runs one job and leaves.

A machine started for one job is given back when the agent exits, so it has
to exit when the job is over, with the job's end, its output and its metrics
sent first - but not wait for ever on a backend that takes none of them.
"""

import types

import pytest

import smith


def _config(**more):
    return smith.Config(backend="http://127.0.0.1:1", name="n", hardware="h", runs="r", python="p", **more)


def _toml(tmp_path):
    path = tmp_path / "smith.toml"
    path.write_text('code = true\npythons = ["3.12"]\ntorch = "2.11.0+cpu"\n')
    return str(path)


def test_the_settings_come_from_the_environment_and_are_off_without_it(tmp_path, monkeypatch):
    for name in ("SMITH_ONCE", "SMITH_STOP_GRACE_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    config = smith.Config.load(_toml(tmp_path))
    assert config.once is False and config.stop_grace == smith.STOP_GRACE_SECONDS == 1800
    monkeypatch.setenv("SMITH_ONCE", "1")
    monkeypatch.setenv("SMITH_STOP_GRACE_SECONDS", "120")
    config = smith.Config.load(_toml(tmp_path))
    assert config.once is True and config.stop_grace == 120


def _agent(monkeypatch, claims, once=True):
    """An agent whose backend hands out ``claims``, with no wait between polls."""
    agent = smith.Agent(_config(once=once))
    monkeypatch.setattr(smith, "POLL_SECONDS", 0.0)
    monkeypatch.setattr(smith, "LOG_SECONDS", 0.0)
    said = []

    def call(method, path, body=None):
        said.append((path.rsplit("/", 1)[-1], body))
        if path.endswith("/claim"):
            return claims.pop(0)
        return [] if method == "GET" else {}

    monkeypatch.setattr(agent.backend, "call", call)
    return agent, said


def _running(tmp_path, monkeypatch):
    output = tmp_path / "job.log"
    output.write_text("one\ntwo\nlast words")

    def start(job, _config):
        return types.SimpleNamespace(
            id=job["id"], run_id="abc", mount=None, process=types.SimpleNamespace(poll=lambda: 3),
            stop_requested_at=None, serve_when_ready=lambda: None, kill=lambda: None, close=lambda: None,
            fault=lambda: None, rendezvous=None, outputs=[smith.LogTail(job["id"], str(output))],
            tail=lambda: "", store="store", python=lambda: "python", job_token="t", mid_push=None,
            push_caches=lambda _config: None)

    monkeypatch.setattr(smith, "Running", start)


def test_once_leaves_after_its_job_with_all_its_logs_sent(tmp_path, monkeypatch):
    # Nothing at first: it goes on asking. A second job is there to be taken.
    agent, said = _agent(monkeypatch, [None, None, {"id": 7}, {"id": 8}])
    _running(tmp_path, monkeypatch)
    shipped = []
    polls = iter([None, None, 0])
    monkeypatch.setattr(smith.subprocess, "Popen", lambda *_a, **_k: shipped.append(1) or types.SimpleNamespace(
        poll=lambda: next(polls)))
    # It returns, and main ends with 0, whatever the job's own exit code.
    assert agent.run() is None
    assert [what for what, _body in said].count("claim") == 3
    assert [line for what, body in said if what == "logs" for line in body["lines"]] == ["one", "two", "last words"]
    assert [body["state"] for what, body in said if what == "7"] == ["running", "failed"]
    assert shipped == [1] and not agent.to_ship and agent.shipping is None and not agent.tails


def test_once_leaves_after_a_job_that_could_not_start(monkeypatch):
    agent, said = _agent(monkeypatch, [{"id": 7}, {"id": 8}])

    def refuse(_job, _config):
        raise RuntimeError("no")

    monkeypatch.setattr(smith, "Running", refuse)
    assert agent.run() is None
    assert [body["state"] for what, body in said if what == "7"] == ["failed"]
    assert [what for what, _body in said].count("claim") == 1


def test_once_does_not_wait_for_ever_on_what_cannot_be_sent(monkeypatch):
    agent = smith.Agent(_config(once=True))
    clock = [1000.0]
    monkeypatch.setattr(smith.time, "monotonic", lambda: clock[0])
    assert not agent.over(), "left before it had a job"
    agent.took = True
    agent.to_ship["store"] = 1.0
    agent.tails = [object()]
    assert not agent.over()
    clock[0] += smith.ONCE_LEAVE_SECONDS + 1
    assert agent.over()


def test_once_leaves_though_the_end_of_its_job_is_never_heard(monkeypatch):
    """With the backend away, the end was said again for ever, and the
    machine paid for as long."""
    agent, _said = _agent(monkeypatch, [{"id": 7}])
    clock = [1000.0]
    monkeypatch.setattr(smith.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(smith.time, "sleep", lambda _s: clock.__setitem__(0, clock[0] + 5))

    def refuse(_job, _config):
        raise RuntimeError("no")

    tried = []

    def report(*args, **_kwargs):
        tried.append(args[1])
        raise smith.Unreachable("down")

    monkeypatch.setattr(smith, "Running", refuse)
    agent.report = report
    assert agent.run() is None
    assert 2 < len(tried) and clock[0] < 1000 + smith.ONCE_LEAVE_SECONDS + 60


def test_once_does_not_wait_on_a_job_that_was_no_run(capsys):
    """`ravex ship` says 2 of a store no run was written in, every time."""
    agent = smith.Agent(_config(once=True))
    agent.to_ship["store"], agent.ship_python["store"], agent.ship_token["store"] = 0.0, "python", "t"
    agent.took, agent.shipping = True, ("store", types.SimpleNamespace(poll=lambda: 2), True)
    agent.ship()
    assert not agent.to_ship and agent.over()
    assert "store holds no run" in capsys.readouterr().out


def test_without_once_the_next_job_is_taken(tmp_path, monkeypatch):
    agent, _said = _agent(monkeypatch, [{"id": 7}, {"id": 8}], once=False)
    _running(tmp_path, monkeypatch)
    monkeypatch.setattr(smith.subprocess, "Popen",
                        lambda *_a, **_k: types.SimpleNamespace(poll=lambda: 0))
    # The end of the claims is what ends the loop.
    with pytest.raises(IndexError):
        agent.run()


def test_once_told_to_stop_unmounts_before_it_exits(monkeypatch):
    done = []
    exits = iter([None, 143])
    agent = smith.Agent(_config(once=True))
    agent.beat = lambda: None
    agent.current = types.SimpleNamespace(
        id=7, run_id="abc", mount=object(), outputs=[], rendezvous=None,
        process=types.SimpleNamespace(poll=lambda: next(exits, 143)), hurry=lambda: None, stop=lambda reason: done.append("stop"),
        close=lambda: None, unmount=lambda: done.append("unmount") or "lost x")
    agent.report = lambda _id, state, message, _run: done.append((state, message))

    def told():
        raise smith.Terminated()

    agent.run = told
    monkeypatch.setattr(smith, "LOG_SECONDS", 0.0)
    monkeypatch.setattr(smith, "Agent", lambda _config: agent)
    monkeypatch.setattr(smith.Config, "load", classmethod(lambda _cls, _path: agent.config))
    monkeypatch.setattr(smith.sys, "argv", ["smith.py"])
    monkeypatch.setattr(smith.signal, "signal", lambda *_args: None)
    with pytest.raises(SystemExit) as exited:
        smith.main()
    assert exited.value.code == 143
    assert done[0] == "stop" and done.index("unmount") > 0
    assert done[-1] == ("interrupted", "the machine running it was stopped\nlost x")
