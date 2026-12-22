"""The folders of its bucket a job needs, copied where its script runs.

The bucket here is a small server that speaks as much S3 as is asked of it.
The last test is the same against a real one, which also checks the signature;
it skips without ``SMITH_TEST_S3_ENDPOINT`` (see ``test_cache_s3.py``).
"""

import http.server
import json
import os
import sys
import threading
import urllib.parse
import urllib.request
import uuid

import pytest

import inputs
import smith
from test_code import _config, _fetched, _job

ENDPOINT = os.environ.get("SMITH_TEST_S3_ENDPOINT")


@pytest.fixture
def s3():
    """The server: ``files`` by key, ``fail`` how many answers go wrong first."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            server.asked.append((self.path, self.headers))
            if server.fail:
                server.fail -= 1
                return self.answer(503, b"")
            key = urllib.parse.unquote(url.path)[len("/b/"):]
            if key:
                if key not in server.files:
                    return self.answer(404, b"")
                return self.answer(200, server.files[key])
            query = dict(urllib.parse.parse_qsl(url.query))
            keys = sorted(k for k in server.files if k.startswith(query["prefix"]))
            start = int(query.get("continuation-token", 0))
            page = "".join("<Contents><Key>%s</Key><Size>%d</Size></Contents>" % (
                urllib.parse.quote_plus(k, safe="/"), len(server.files[k])) for k in keys[start:start + 2])
            more = "<NextContinuationToken>%d</NextContinuationToken>" % (start + 2) if len(keys) > start + 2 else ""
            self.answer(200, ("<R><EncodingType>url</EncodingType>%s%s</R>" % (page, more)).encode())

        def answer(self, status, body):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.files, server.asked, server.fail = {}, [], 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def _storage(server, **more):
    return dict({"type": "s3", "bucket": "b", "prefix": "team", "endpoint": "http://127.0.0.1:%d" % server.server_port,
                 "region": "auto", "access_key": "KEY", "secret_key": "SECRET", "session_token": "TOKEN"}, **more)


def _copy(server, folders, root):
    said = []
    return inputs.copy(inputs.Bucket(_storage(server)), folders, str(root), said.append), said


def test_every_file_goes_where_its_key_says_over_every_page(s3, tmp_path):
    s3.files = {"d/%d a&b+.bin" % n: b"x" * n for n in range(5)}
    s3.files.update({"d/deep/er/f.txt": b"deep", "d/empty/": b"", "dd/not mine": b"no"})
    assert _copy(s3, ["d"], tmp_path)[0] == (6, 14)
    assert (tmp_path / "3 a&b+.bin").read_bytes() == b"xxx"
    assert (tmp_path / "deep" / "er" / "f.txt").read_bytes() == b"deep"
    assert not (tmp_path / "not mine").exists() and not list(tmp_path.rglob(".partial-*"))
    # The keys sign the headers and are never in a URL, which servers log.
    path, headers = s3.asked[0]
    assert "KEY" not in path and "TOKEN" not in path and headers["x-amz-security-token"] == "TOKEN"
    assert not any("SECRET" in value for value in headers.values())


def test_the_later_folder_wins_and_it_is_said(s3, tmp_path):
    s3.files = {"one/vocab.json": b"1", "two/vocab.json": b"22"}
    (tmp_path / "vocab.json").write_text("the repository's")
    done, said = _copy(s3, ["one", "two", "none"], tmp_path)
    assert done == (1, 2) and (tmp_path / "vocab.json").read_bytes() == b"22"
    assert said == ["vocab.json is in one and in two: the second is used", "none has no files"]


@pytest.mark.parametrize("name", ["../out", "a/../../out", "a//b", "a\\..\\out", "./a"])
def test_a_key_that_leaves_the_folder_is_refused(s3, tmp_path, name):
    s3.files = {"d/" + name: b"x"}
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ValueError):
        _copy(s3, ["d"], root)
    assert not list(root.iterdir()) and not (tmp_path / "out").exists()


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need privileges on Windows")
def test_a_link_of_the_repository_leads_nowhere_else(s3, tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir(), outside.mkdir()
    (root / "data").symlink_to(outside)
    s3.files = {"d/data/x": b"x"}
    with pytest.raises(ValueError, match="leads out"):
        _copy(s3, ["d"], root)
    assert not list(outside.iterdir())


def test_a_bucket_that_stumbles_is_asked_again_and_one_that_refuses_is_not(s3, tmp_path, monkeypatch):
    monkeypatch.setattr(inputs.time, "sleep", lambda seconds: None)
    s3.files = {"d/x": b"x"}
    s3.fail = 3
    assert _copy(s3, ["d"], tmp_path)[0] == (1, 1)
    s3.asked.clear()
    with pytest.raises(OSError, match="d/gone: the bucket answered 404"):
        inputs._fetch(inputs.Bucket(_storage(s3)), "d/gone", 1, str(tmp_path / "gone"))
    assert len(s3.asked) == 1
    with pytest.raises(OSError, match="1 bytes came of 2"):
        inputs._fetch(inputs.Bucket(_storage(s3)), "d/x", 2, str(tmp_path / "x2"))
    assert not (tmp_path / "x2").exists() and not list(tmp_path.glob(".partial-*"))


def _run(tmp_path, job):
    running = smith.Running(job, _config(tmp_path))
    status = running.process.wait(timeout=60)
    with open(running.log_path, encoding="utf-8") as handle:
        return status, handle.read()


def test_a_job_finds_its_files_beside_its_code(s3, tmp_path):
    _fetched(tmp_path, {"train.py": "print('read', open('data/vocab.json').read())"})
    s3.files = {"team/sets/vocab/data/vocab.json": b"the vocabulary"}
    status, out = _run(tmp_path, dict(_job("train.py"), storage=_storage(s3), inputs=["sets/vocab"]))
    assert status == 0 and "read the vocabulary" in out and "copied 1 files the job needs" in out


def test_a_job_whose_files_do_not_come_does_not_start(s3, tmp_path):
    _fetched(tmp_path, {"train.py": "print('started')"})
    s3.files = {"team/sets/vocab/..": b"x"}
    status, out = _run(tmp_path, dict(_job("train.py"), storage=_storage(s3), inputs=["sets/vocab"]))
    assert status == 2 and "were not copied" in out and "started" not in out.replace("did not start", "")


@pytest.mark.parametrize("folder", ["../other", "/abs", "a/../b", "-o", ""])
def test_a_folder_that_is_not_one_is_refused(s3, tmp_path, folder):
    with pytest.raises(RuntimeError, match="not a folder"):
        smith.Running(dict(_job("train.py"), storage=_storage(s3), inputs=[folder]), _config(tmp_path))


def test_without_its_bucket_the_job_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="brought no bucket"):
        smith.Running(dict(_job("train.py"), inputs=["sets"]), _config(tmp_path))


@pytest.mark.skipif(not ENDPOINT, reason="SMITH_TEST_S3_ENDPOINT is not set; no S3 endpoint to test against")
def test_a_real_bucket_takes_the_signature(tmp_path):
    bucket = inputs.Bucket({
        "bucket": os.environ.get("SMITH_TEST_S3_BUCKET", "moonclip-test"), "endpoint": ENDPOINT,
        "access_key": os.environ.get("SMITH_TEST_S3_ACCESS_KEY", "minioadmin"),
        "secret_key": os.environ.get("SMITH_TEST_S3_SECRET_KEY", "minioadmin")})
    folder = "inputs-" + uuid.uuid4().hex[:8]
    moonclip = pytest.importorskip("moonclip")
    store = moonclip.Bucket(bucket.bucket, endpoint=ENDPOINT, access_key=bucket.access_key,
                            secret_key=bucket.secret_key, path_style=True)
    store.put(folder + "/a b/c&d+é.bin", b"bytes")
    assert inputs.copy(bucket, [folder], str(tmp_path)) == (1, 5)
    assert (tmp_path / "a b" / "c&d+é.bin").read_bytes() == b"bytes"
