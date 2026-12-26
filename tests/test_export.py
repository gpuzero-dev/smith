"""What is done with a run's store once it is over (GPU-644): the agent's half
on any machine, and ``export.py`` itself where there is a Moonclip that has it."""

import json
import sys
import time
import types
import zlib

import pytest

import export
import smith

ASKED = {"format": "safetensors", "compact": True, "keep": [40]}
MODEL = {"step": 90, "format": "safetensors", "files": [{"name": "model.safetensors", "size": 5, "crc32": 7}]}


@pytest.fixture
def ends(tmp_path, monkeypatch):
    """``ends(script, ...)``: end a job whose ``export.py`` is ``script``; what
    the backend was told, and what the run's log says."""

    def ends(script, code=0, stopped=False, asked=ASKED, storage={"RAVEX_STORAGE_BUCKET": "b"}, answers=None):
        path = tmp_path / "script.py"
        path.write_text(script)
        monkeypatch.setattr(smith, "EXPORT_SCRIPT", str(path))
        monkeypatch.setattr(smith, "POLL_SECONDS", 0.05)
        monkeypatch.setattr(smith.time, "sleep", lambda _s: None)
        agent = smith.Agent(smith.Config(backend="http://127.0.0.1:1", name="n", hardware="h", runs=str(tmp_path), python="p"))
        said = []

        def call(method, path, body=None):
            said.append((path, body))
            if path.endswith("/finish"):
                answer = answers.pop(0) if answers else asked
                if isinstance(answer, Exception):
                    raise answer
                return answer
            return {"state": "cancelled" if stopped else "running"} if method == "PATCH" else {}

        monkeypatch.setattr(agent.backend, "call", call)
        log = tmp_path / "job.log"
        log.write_text("last words\n")
        running = types.SimpleNamespace(
            id=7, run_id="abc", mount=None, process=types.SimpleNamespace(poll=lambda: code), log_path=str(log),
            stop_requested_at=time.monotonic() if stopped else None, serve_when_ready=lambda: None, kill=lambda: None,
            close=lambda: None, fault=lambda: None, rendezvous=None, outputs=[smith.LogTail(7, str(log))],
            tail=lambda: "", store=str(tmp_path / "abc"), storage_env=storage, models_prefix="_models/abc", job_dir="",
            as_job={}, python=lambda: sys.executable, job_token="t", mid_push=None, push_caches=lambda _config: None)
        running.say = lambda line: smith.Running.say(running, line)
        agent.current = running
        agent.tails.extend(running.outputs)
        agent.watch()
        end = [body for path, body in said if path == "/api/jobs/7"][-1]
        return types.SimpleNamespace(end=end, said=said, log=log.read_text())

    return ends


def _says(answer):
    return "import json, sys\nspec = json.loads(sys.argv[1])\nprint('noise')\nprint(json.dumps(%r))\n" % (answer,)


def test_a_finished_run_reports_its_model_with_its_end(ends):
    told = ends(_says({"model": MODEL, "dropped": [1, 2]}))
    assert told.end == {"state": "finished", "run_id": "abc", "model": MODEL}
    assert ("/api/jobs/7/finish", {"state": "finished"}) in told.said
    assert "model.safetensors" in told.log and "2 earlier checkpoints removed" in told.log


def test_the_script_is_told_where_and_what_and_holds_no_secret_of_the_agent(ends, tmp_path, monkeypatch):
    monkeypatch.setenv("SMITH_TOKEN", "s3cret")
    ends("import json, os, sys\nopen(%r, 'w').write(json.dumps([json.loads(sys.argv[1]), dict(os.environ)]))\nprint('{}')\n"
         % str(tmp_path / "seen"), storage={"RAVEX_STORAGE_BUCKET": "b", "MOONCLIP_S3_ACCESS_KEY": "k"})
    spec, environ = json.loads((tmp_path / "seen").read_text())
    assert spec == {"store": str(tmp_path / "abc"), "models": "_models/abc", "format": "safetensors", "compact": True,
                    "keep": [40], "scratch": str(tmp_path)}
    assert environ["MOONCLIP_S3_ACCESS_KEY"] == "k" and "SMITH_TOKEN" not in environ


def test_a_run_its_person_stopped_is_finished_too(ends):
    told = ends(_says({"model": MODEL}), code=130, stopped=True)
    assert told.end["message"] == "stopped on request" and told.end["model"] == MODEL
    assert ("/api/jobs/7/finish", {"state": "stopped"}) in told.said


@pytest.mark.parametrize("how", [
    {"code": 3}, {"storage": {}}, {"asked": {}}, {"asked": {"format": None, "compact": False}},
    {"answers": [smith.Refusal("404", 404)]},
])
def test_a_store_is_left_alone(ends, how):
    told = ends("raise SystemExit('it ran')", **how)
    assert "model" not in told.end and told.log == "last words\n"


def test_a_backend_that_is_away_for_a_moment_is_asked_again(ends):
    told = ends(_says({"model": MODEL}), answers=[smith.Unreachable("no"), smith.Refusal("503", 503), ASKED])
    assert told.end["model"] == MODEL


def test_a_failure_there_does_not_fail_the_run(ends):
    told = ends("raise OSError('No space left on device')")
    assert told.end == {"state": "finished", "run_id": "abc"}
    assert "No space left on device" in told.log and "Every checkpoint was kept" in told.log


def test_one_that_never_ends_is_ended(ends, monkeypatch):
    monkeypatch.setattr(smith, "EXPORT_SECONDS", 0.5)
    told = ends("import threading\nthreading.Event().wait()")
    assert told.end == {"state": "finished", "run_id": "abc"} and "took more than" in told.log


def test_each_model_has_a_file_of_its_own_name():
    assert export.file_names(["m"], "pt") == {"m": "model.pt"}
    names = export.file_names(["gen/net", "gen net", "../.."], "safetensors")
    assert names == {"gen/net": "gen-net.safetensors", "gen net": "gen-net-1.safetensors", "../..": "model.safetensors"}


def test_a_model_in_pieces_is_not_a_model():
    with pytest.raises(export.Skipped, match="one for each GPU"):
        export.models_of({"sharded": {"m": {"layout": "per_rank", "model": {}}}})
    with pytest.raises(export.Skipped, match="no model"):
        export.models_of({"models": {}, "sharded": {}})


class _Bucket:
    """Moonclip's, in memory."""

    objects = {"_models/abc/model.pt": b"of an end before"}

    def __init__(self, bucket, prefix, endpoint, region, path_style):
        self.prefix = prefix + "/"

    def put_file(self, path, source):
        with open(source, "rb") as handle:
            self.objects[self.prefix + path] = handle.read()

    def list(self, prefix):
        return [name[len(self.prefix):] for name in self.objects if name.startswith(self.prefix)]

    def delete(self, path):
        del self.objects[self.prefix + path]


def test_the_weights_are_the_last_checkpoints_and_the_store_is_reduced(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    moonclip = pytest.importorskip("moonclip")
    if not hasattr(moonclip, "write_tensors"):
        pytest.skip("this Moonclip is older than it")
    store = tmp_path / "abc"
    manager = moonclip.MoonclipManager(storage_root=str(store))
    for step in (10, 20, 30):
        state = {"step": step, "models": {"m": {"w": torch.full((4, 3), float(step)), "extra": None}},
                 "optimizers": {"o": {"exp_avg": torch.ones(12)}}, "sharded": {}}
        tensors, _ = moonclip.flatten_state_dict(state, export.STATE)
        manager.save_tensors(step=step, tensors=tensors, metadata={}, full=True)
    manager.flush()
    del manager
    real = moonclip.MoonclipManager

    class Local:
        """The store on this disk, with no bucket behind it."""

        compact = real.compact

        def __new__(cls, storage_root, **_bucket):
            return real(storage_root=storage_root)

    monkeypatch.setattr(moonclip, "MoonclipManager", Local)
    monkeypatch.setattr(moonclip, "Bucket", _Bucket)
    monkeypatch.setenv("RAVEX_STORAGE_BUCKET", "b")
    spec = {"store": str(store), "models": "_models/abc", "format": "safetensors", "compact": True, "keep": [10],
            "scratch": str(tmp_path)}
    assert export.main(["export.py", json.dumps(spec)]) == 0
    done = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    data = _Bucket.objects["_models/abc/model.safetensors"]
    assert done["model"] == {"step": 30, "format": "safetensors",
                             "files": [{"name": "model.safetensors", "size": len(data), "crc32": zlib.crc32(data)}]}
    assert data.endswith(torch.full((12,), 30.0).numpy().tobytes())
    assert list(_Bucket.objects) == ["_models/abc/model.safetensors"], "the file of an end before is gone"
    assert done["dropped"] == [20]
    assert [one["step"] for one in real(storage_root=str(store)).list_snapshots()] == [10, 30]
    assert not list(tmp_path.glob("export-*"))

    (tmp_path / "none").mkdir()
    assert export.main(["export.py", json.dumps(dict(spec, store=str(tmp_path / "none")))]) == 0
    assert "wrote no checkpoint" in capsys.readouterr().out
