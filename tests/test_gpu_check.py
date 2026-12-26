"""Tests for _GPU_CHECK diagnostics and fail-fast nvidia-smi pre-check."""

import json
import os
import stat
import subprocess
import sys

import pytest

import smith


def _fake_torch(tmp_path, body: str) -> dict:
    (tmp_path / "torch.py").write_text(body, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def test_gpu_check_reports_timing_and_stages(tmp_path):
    env = _fake_torch(
        tmp_path,
        """
class _Cuda:
    @staticmethod
    def is_available():
        return True
    @staticmethod
    def device_count():
        return 1
    @staticmethod
    def get_device_name(i):
        return "Fake GPU"

cuda = _Cuda()

class _Tensor:
    def __mul__(self, other):
        return self
    def sum(self):
        return self
    def item(self):
        return 2048.0

def ones(n, device=None):
    return _Tensor()
""",
    )
    done = subprocess.run(
        [sys.executable, "-c", smith._GPU_CHECK, "1"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line.strip() for line in done.stdout.splitlines() if line.strip()]
    assert "stage: importing torch" in lines
    assert any(line.startswith("stage: torch imported in ") for line in lines)
    assert "stage: testing GPU 0" in lines
    assert "1 GPU(s): Fake GPU (import " in lines[-1]
    assert "cuda " in lines[-1] and "compute " in lines[-1]


def test_gpu_check_timeout_reports_stuck_stage(tmp_path):
    env = _fake_torch(
        tmp_path,
        """
import time
time.sleep(5)
""",
    )
    with pytest.raises(subprocess.TimeoutExpired) as exc_info:
        subprocess.run(
            [sys.executable, "-c", smith._GPU_CHECK, "1"],
            env=env,
            capture_output=True,
            text=True,
            timeout=0.5,
        )
    out = exc_info.value.stdout
    if isinstance(out, bytes):
        out = out.decode("utf-8", "replace")
    assert "stage: importing torch" in out


def test_prepare_fails_fast_on_nvidia_smi_before_environment(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if os.name == "nt":
        smi = bin_dir / "nvidia-smi.cmd"
        smi.write_text("@echo off\necho NVIDIA-SMI has failed 1>&2\nexit /b 1\n", encoding="utf-8")
    else:
        smi = bin_dir / "nvidia-smi"
        smi.write_text("#!/bin/sh\necho 'NVIDIA-SMI has failed' >&2\nexit 1\n", encoding="utf-8")
        smi.chmod(smi.stat().st_mode | stat.S_IXUSR)

    env_sentinel = tmp_path / "env_called"
    env_script = tmp_path / "fake_env.py"
    env_script.write_text(f"open({str(env_sentinel)!r}, 'w').close()\n", encoding="utf-8")

    fault_file = tmp_path / "job.fault"
    spec = {
        "template": {"python": "3.12", "torch": "2.11.0+cu128", "ravex": "0.25.0", "moonclip": "0.6.0"},
        "envs": str(tmp_path / "envs"),
        "environment_script": str(env_script),
        "locks": None,
        "signed": None,
        "gpu": True,
        "gpu_check": True,
        "gpu_check_script": smith._GPU_CHECK,
        "gpu_check_seconds": 180.0,
        "nvidia_smi_seconds": 10.0,
        "gpu_checked": str(tmp_path / "gpus-checked"),
        "fault_file": str(fault_file),
        "ready": str(tmp_path / "job.ready"),
        "code": None,
        "prepares": False,
        "inputs": [],
        "inputs_script": "",
        "script": "train.py",
        "gpus": 1,
        "launcher": "",
        "launcher_file": "",
        "flags": [],
        "caches": [],
        "cache_script": "",
        "cache_reads": [],
        "cache_store": None,
        "wheels": str(tmp_path / "wheels"),
        "wheels_store": None,
        "wheels_report": None,
        "job_user": None,
        "shared_uv": str(tmp_path / "uv"),
        "work": None,
        "kill_user": "",
        "seal": "",
    }
    env = dict(os.environ)
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["SMITH_PREPARE"] = json.dumps(spec)

    done = subprocess.run(
        [sys.executable, "-c", smith._PREPARE],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 3
    assert not env_sentinel.exists()
    assert fault_file.read_text(encoding="utf-8").startswith("the GPU check failed: nvidia-smi failed:")


def test_prepare_disk_check_warns_and_fails_when_below_min(tmp_path):
    env_sentinel = tmp_path / "env_called"
    env_script = tmp_path / "fake_env.py"
    env_script.write_text(f"open({str(env_sentinel)!r}, 'w').close()\n", encoding="utf-8")

    fault_file = tmp_path / "job.fault"
    envs_dir = tmp_path / "envs"
    spec = {
        "template": {"python": "3.12", "torch": "2.11.0+cu128", "ravex": "0.25.0", "moonclip": "0.6.0"},
        "envs": str(envs_dir),
        "environment_script": str(env_script),
        "locks": None,
        "signed": None,
        "gpu": True,
        "gpu_check": True,
        "gpu_check_script": smith._GPU_CHECK,
        "gpu_check_seconds": 180.0,
        "nvidia_smi_seconds": 10.0,
        "disk_check_mb": 1,
        "disk_warn_mb_s": 30.0,
        "min_disk_mb_s": 1e9,
        "gpu_checked": str(tmp_path / "gpus-checked"),
        "fault_file": str(fault_file),
        "ready": str(tmp_path / "job.ready"),
        "code": None,
        "prepares": False,
        "inputs": [],
        "inputs_script": "",
        "script": "train.py",
        "gpus": 1,
        "launcher": "",
        "launcher_file": "",
        "flags": [],
        "caches": [],
        "cache_script": "",
        "cache_reads": [],
        "cache_store": None,
        "wheels": str(tmp_path / "wheels"),
        "wheels_store": None,
        "wheels_report": None,
        "job_user": None,
        "shared_uv": str(tmp_path / "uv"),
        "work": None,
        "kill_user": "",
        "seal": "",
    }
    env = dict(os.environ)
    env["PATH"] = str(tmp_path / "empty_path")
    env["SMITH_PREPARE"] = json.dumps(spec)

    done = subprocess.run(
        [sys.executable, "-c", smith._PREPARE],
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 3
    assert not env_sentinel.exists()
    assert fault_file.read_text(encoding="utf-8").startswith("the disk check failed:")
    assert not any(p.name.startswith(".disk-check-") for p in envs_dir.iterdir())


def test_caches_includes_cuda_cache_path():
    assert ("cuda", "CUDA_CACHE_PATH", "torch") in smith.CACHES
    assert '("triton", "inductor", "tilelang", "cuda")' in smith._PREPARE


def test_prepare_parallelizes_cache_pulls():
    assert "concurrent.futures.ThreadPoolExecutor(max_workers=len(entries))" in smith._PREPARE
    assert "SMITH_SKIP_UV_CACHE" in smith._PREPARE


def test_hand_over_preserves_jobs_cache_and_removes_old_job_dir(tmp_path, monkeypatch):
    import types

    runs = tmp_path / "runs"
    old_job = runs / "_jobs" / "1" / "home"
    old_job.mkdir(parents=True)
    cached = runs / "_jobs" / "cache" / "triton" / "k1"
    cached.parent.mkdir(parents=True)
    cached.write_text("kernel", encoding="utf-8")

    monkeypatch.setattr(smith, "kill_user", lambda identity: None)
    monkeypatch.setattr(smith.os, "lchown", lambda path, uid, gid: None, raising=False)

    running = types.SimpleNamespace(
        identity=(10001, 10001),
        job_dir=str(runs / "_jobs" / "2"),
        cache_root=str(runs / "_jobs" / "cache"),
        wheels=str(runs / "_jobs" / "cache" / "wheels"),
        caches=[("triton", str(runs / "_jobs" / "cache" / "triton"), "triton")],
    )
    cfg = types.SimpleNamespace(runs=str(runs))
    store = str(runs / "run-001")

    smith.Running._hand_over(running, cfg, store)
    assert not (runs / "_jobs" / "1").exists()
    assert cached.is_file()

    monkeypatch.setenv("SMITH_WIPE_CACHE", "1")
    smith.Running._hand_over(running, cfg, store)
    assert not cached.exists()


def test_cache_transfers_and_parallel_sign_reads(monkeypatch):
    import cache as _cache

    assert _cache.TRANSFERS == 32
    monkeypatch.setattr(_cache, "SIGN_AT_ONCE", 2)
    store = _cache.SignedStore("https://example.com/sign", "tok")
    monkeypatch.setattr(
        store,
        "_ask",
        lambda op, path, size=None, paths=None: {
            "urls": {p: "https://bucket.example.com/" + p for p in paths},
            "expires": 600,
        },
    )
    store.sign_reads("triton/abc/files/", ["a", "b", "c", "d", "e"])
    assert len(store._signed) == 5
