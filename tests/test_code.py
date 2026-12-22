"""A job that runs a repository's file (GPU-497).

The job names the path of a Python file of the commit, not a script of a
manifest the repository would have to carry: what is held here is that the
path is checked before anything runs - a Python file inside the checkout and
nothing else - and that the file the person chose is the one that runs.
"""

import ast
import json
import os
import re
import sys

import pytest

import smith
from made import RUNTIMES, TEMPLATE, made

COMMIT = "a" * 40
REPO = "https://github.com/someone/model"


def _config(tmp_path):
    return smith.Config(backend="http://127.0.0.1:1", name="n", hardware="h", runs=str(tmp_path / "runs"),
                        python=sys.executable, scripts={}, code=True, **RUNTIMES)


def _job(script):
    return {"id": 1, "script": script, "mode": "fresh", "name": "n", "run_ref": "r-001", "params": {"lr": 0.1},
            "code": {"repo": REPO, "commit": COMMIT}, "template": TEMPLATE}


def _fetched(tmp_path, files):
    """The commit as a node holds it once fetched, so nothing is fetched."""
    tree = tmp_path / "runs" / "_code" / "github.com-someone-model" / COMMIT
    for name, text in files.items():
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(text)
    flavour = made(tmp_path / "runs")
    (tree / ".smith-fetched").write_text("")
    (tree / (".smith-ready-" + flavour)).write_text(json.dumps({"python": sys.executable}))
    return tree


@pytest.mark.parametrize("script", ["../train.py", "/etc/train.py", "train.sh", "train", "a b.py", "", "x/../y.py"])
def test_a_path_that_is_not_a_python_file_of_the_repository_is_refused(tmp_path, script):
    with pytest.raises(RuntimeError):
        smith.Running._checked_code(_job(script), _config(tmp_path))


def test_the_file_the_person_chose_runs_with_its_parameters(tmp_path):
    _fetched(tmp_path, {
        "train.py": "print('wrong file')",
        "scripts/train.py": "import sys; print('ran', sys.argv[1:])",
    })
    running = smith.Running(_job("scripts/train.py"), _config(tmp_path))
    assert running.process.wait(timeout=60) == 0
    with open(running.log_path, encoding="utf-8") as handle:
        out = handle.read()
    assert "ran ['--lr', '0.1']" in out and "wrong file" not in out


def test_a_file_the_commit_does_not_have_stops_the_job_and_says_so(tmp_path):
    _fetched(tmp_path, {"train.py": "print('x')"})
    running = smith.Running(_job("missing.py"), _config(tmp_path))
    assert running.process.wait(timeout=60) == 2
    with open(running.log_path, encoding="utf-8") as handle:
        assert "has no file missing.py to run" in handle.read()


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need privileges on Windows")
def test_a_link_out_of_the_checkout_is_not_run(tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("print('escaped')")
    tree = _fetched(tmp_path, {"train.py": "print('x')"})
    (tree / "link.py").symlink_to(outside)
    running = smith.Running(_job("link.py"), _config(tmp_path))
    assert running.process.wait(timeout=60) == 2
    with open(running.log_path, encoding="utf-8") as handle:
        assert "escaped" not in handle.read()


def test_a_job_s_secrets_reach_its_training_and_not_what_runs_as_the_agent(tmp_path, monkeypatch):
    """GPU-619: the preparer makes the template's environment and fetches the
    commit as the agent. A secret named UV_INDEX_URL there installed the job's
    own packages where the next jobs run them; so the secrets reach only the
    job's own code, and never over what smith sets for it."""
    tree = _fetched(tmp_path, {"train.py": "import os; print('token', os.environ.get('HF_TOKEN'), "
                                           "'index', os.environ.get('UV_INDEX_URL'))"})
    flavour = next(name[len(".smith-ready-"):] for name in os.listdir(tree) if name.startswith(".smith-ready-"))
    seen = tmp_path / "seen.json"
    fake = tmp_path / "environment.py"
    fake.write_text(
        "import json, os, sys\n"
        "out = sys.argv[sys.argv.index('--out') + 1]\n"
        "open(os.environ['TEST_SEEN'], 'w').write(json.dumps(dict(os.environ)))\n"
        "json.dump({'python': sys.executable, 'flavour': os.environ['TEST_FLAVOUR']}, open(out, 'w'))\n"
    )
    monkeypatch.setattr(smith, "ENVIRONMENT_SCRIPT", str(fake))
    monkeypatch.setenv("TEST_SEEN", str(seen))
    monkeypatch.setenv("TEST_FLAVOUR", flavour)
    job = dict(_job("train.py"), secrets={"HF_TOKEN": "hf-of-the-job", "UV_INDEX_URL": "http://index.of.the.job"})

    running = smith.Running(job, _config(tmp_path))
    assert running.process.wait(timeout=60) == 0

    environment = json.loads(seen.read_text())
    assert "HF_TOKEN" not in environment and "UV_INDEX_URL" not in environment
    assert not any("hf-of-the-job" in value for value in environment.values())
    with open(running.log_path, encoding="utf-8") as handle:
        assert "token hf-of-the-job index http://index.of.the.job" in handle.read()


def test_rendezvous_env_holds_only_its_own_token_and_no_job_or_git_secrets(tmp_path):
    """The rendezvous process runs as the job's user and outlives the job, so
    its environment must never carry SMITH_GIT_TOKEN, job secrets, cache keys
    or bucket credentials that training code could read from /proc."""
    _fetched(tmp_path, {"train.py": "print('ok')"})
    cfg = smith.Config(
        backend="http://127.0.0.1:1",
        name="n",
        hardware="h",
        runs=str(tmp_path / "runs"),
        python=sys.executable,
        scripts={},
        code=True,
        cache_service=True,
        **RUNTIMES,
    )
    job = {
        **_job("train.py"),
        "job_token": "gzjt_secret_job_token",
        "code": {"repo": REPO, "commit": COMMIT, "token": "ghs_private_repo_token"},
        "secrets": {"HF_TOKEN": "hf_secret_value"},
        "storage": {
            "bucket": "b",
            "prefix": "p",
            "access_key": "AKIA_TEST",
            "secret_key": "SECRET_ACCESS",
            "session_token": "SESS_TOKEN",
        },
        "outer": {"serve": 29400, "token": "rvx_outer_token"},
    }
    running = smith.Running(job, cfg)
    assert running.process.wait(timeout=60) == 0

    assert running.rendezvous_env.get("RAVEX_JOB_TOKEN") == "rvx_outer_token"
    for forbidden in (
        "SMITH_GIT_TOKEN",
        smith.JOB_SECRETS_ENV,
        "SMITH_PREPARE",
        "SMITH_CACHE_TOKEN",
        "RAVEX_METRICS_TOKEN",
        "MOONCLIP_S3_ACCESS_KEY",
        "MOONCLIP_S3_SECRET_KEY",
        "MOONCLIP_S3_SESSION_TOKEN",
        "HF_TOKEN",
    ):
        assert forbidden not in running.rendezvous_env
    joined = "\n".join(running.rendezvous_env.values())
    for secret in ("ghs_private_repo_token", "hf_secret_value", "gzjt_secret_job_token", "SECRET_ACCESS"):
        assert secret not in joined


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need privileges on Windows")
def test_prepare_never_follows_a_marker_symlink_when_writing(tmp_path):
    """A symlink at .smith-ready-<flavour> planted inside the checkout must be
    replaced with a regular marker file rather than followed to overwrite the
    link's target."""
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me intact", encoding="utf-8")
    tree = _fetched(tmp_path, {"train.py": "print('ran ok')"})
    ready = next(tree / name for name in os.listdir(tree) if name.startswith(".smith-ready-"))
    ready.unlink()
    ready.symlink_to(victim)

    running = smith.Running(_job("train.py"), _config(tmp_path))
    assert running.process.wait(timeout=60) == 0
    assert victim.read_text(encoding="utf-8") == "keep me intact"
    assert not ready.is_symlink() and ready.is_file()


PLAIN = "import os, data.text\nprint('ran without')"


@pytest.mark.parametrize("files, without", [
    ({"prepare.py": PLAIN, "data/text.py": "import re", "train.py": "import torch"}, True),
    ({"prepare.py": PLAIN, "data/text.py": "from . import tokens", "data/tokens.py": "import torchtext"}, False),
    ({"prepare.py": PLAIN, "data/text.py": "", "data/__init__.py": "import ravex"}, False),
    ({"prepare.py": "def f():\n    from src.lib import x", "src/lib/x.py": "import torch"}, False),
    ({"prepare.py": "import os", "requirements.txt": "numpy\ntorch>=2"}, False),
    ({"prepare.py": "import os", "requirements.txt": "numpy"}, True),
    ({"prepare.py": "not python at all"}, False),
])
def test_a_script_is_given_torch_only_if_it_reaches_it(tmp_path, files, without):
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    source = next(node for node in ast.parse(smith._PREPARE).body
                  if isinstance(node, ast.FunctionDef) and node.name == "needs_libraries")
    names = {"ast": ast, "os": os, "re": re}
    exec(ast.unparse(source), names)
    assert names["needs_libraries"](str(tmp_path), "prepare.py") is not without


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need privileges on Windows")
def test_a_linked_folder_counts_as_reaching_torch(tmp_path):
    (tmp_path / "prepare.py").write_text("import data.text")
    (tmp_path / "data").symlink_to(tmp_path)
    source = next(node for node in ast.parse(smith._PREPARE).body
                  if isinstance(node, ast.FunctionDef) and node.name == "needs_libraries")
    names = {"ast": ast, "os": os, "re": re}
    exec(ast.unparse(source), names)
    assert names["needs_libraries"](str(tmp_path), "prepare.py")


def test_a_job_that_prepares_files_runs_without_torch_and_reads_no_cache(tmp_path, monkeypatch):
    popped = 'spec = json.loads(os.environ.pop("SMITH_PREPARE"))'
    assert popped in smith._PREPARE
    monkeypatch.setattr(smith, "_PREPARE", smith._PREPARE.replace(popped, popped + '; spec["prepares"] = True'))
    _fetched(tmp_path, {"prepare.py": "print('ran without')"})
    made(tmp_path / "runs", {"python": "3.12"})
    config = _config(tmp_path)
    config.cache_service = True
    running = smith.Running(dict(_job("prepare.py"), job_token="gzjt_the-jobs"), config)
    assert running.process.wait(timeout=60) == 0
    with open(running.log_path, encoding="utf-8") as handle:
        out = handle.read()
    assert "runs without them" in out and "ran without" in out and "cache" not in out
    # Nothing is shipped or pushed with a Python that has no Ravex.
    assert running.python() is None
