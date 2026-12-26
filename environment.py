"""The environment a job trains in, made from its template (GPU-523).

A job says what it trains with - ``{python, torch, ravex, moonclip}``, the
exact versions - and this makes that environment on the node, once: a
Python of that version, PyTorch from the image's lock for it when that is
the build asked for, else from PyTorch's own index (the CPU build on a
machine with no GPU), then Ravex and Moonclip and what Ravex reads
the machine with. The image carries none of it but uv and the locks, so a
release of Ravex or Moonclip needs no new image.

**One Python per template.** uv installs that version into the template's own
folder, and the packages go into its own ``site-packages``, not a virtual
environment: a repository's requirements are then a virtual environment on
top of it with ``--system-site-packages``, as they were on top of the image's
Python, so they see torch and Ravex and add to them.

**Made once, known by a marker.** A folder half made - a node lost halfway,
a failed install - has no marker and is made again from nothing. Two jobs
making the same template at the same moment on one machine would race;
smith runs one job at a time (shortcut: no lock, add one if an agent ever
runs two jobs at once).

**Ravex's scripts.** A script of the agent's own named ``ravex:<path>`` is a
file of that Ravex release's source - its examples and benches, which the
wheel does not carry - fetched once per release from its tag.

Standard library only, like smith; run as a script with smith's own Python:
``environment.py ensure --template '<json>' --root <dir> --out <file>``
writes ``{"python": ...}`` there, ``tree`` the release's folder.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from typing import Any, Dict, List, Optional

#: A version as the backend sends one: digits, dots, and a local part.
_VERSION = re.compile(r"[0-9][0-9A-Za-z.+_-]{0,31}")
_PYTHON = re.compile(r"3\.[0-9]{1,2}")
RAVEX_SOURCE = "https://github.com/gpuzero-dev/ravex/archive/refs/tags/v%s.tar.gz"
#: Where the CPU build of PyTorch is published; PyPI's own is CUDA's.
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
#: And each CUDA build, ``cu130`` and the like.
CUDA_INDEX = "https://download.pytorch.org/whl/%s"
#: What Ravex samples the machine with, in every job's environment, pinned
#: (GPU-530): the newest on the day each environment was made was code no one
#: had chosen, in every job. psutil's abi3 wheels and nvidia-ml-py's pure
#: Python one serve every Python a template may name. Moved by hand.
PSUTIL = "psutil==7.2.2"
NVIDIA_ML_PY = "nvidia-ml-py==13.615.71"


def say(message: str) -> None:
    print("[smith] " + message, flush=True)


def checked(template: Dict[str, Any]) -> Dict[str, str]:
    """The template's versions, each held to what a version can be: they
    become folder names and arguments to uv. All four, or the Python alone for
    a script that uses none of the libraries."""
    out = {}
    for key in ("python",) if set(template) == {"python"} else ("python", "torch", "ravex", "moonclip"):
        value = str(template.get(key) or "")
        pattern = _PYTHON if key == "python" else _VERSION
        if not pattern.fullmatch(value):
            raise ValueError("the job's %s version %r is not one" % (key, value))
        out[key] = value
    return out


def folder(root: str, template: Dict[str, str]) -> str:
    if "torch" not in template:
        return os.path.join(root, "py" + template["python"])
    name = "py{python}-torch{torch}-ravex{ravex}-moonclip{moonclip}".format(**template)
    return os.path.join(root, re.sub(r"[^A-Za-z0-9_.-]", "_", name))


def lock_for(locks: Optional[str], python: str) -> Optional[str]:
    """The image's lock of PyTorch for this Python, ``cp312.json`` and the like."""
    if not locks:
        return None
    path = os.path.join(locks, "cp%s.json" % python.replace(".", ""))
    return path if os.path.isfile(path) else None


def _locked(lock: Optional[str], torch: str) -> bool:
    """Whether the image's lock is of this very build of PyTorch."""
    if not lock:
        return False
    with open(lock, encoding="utf-8") as handle:
        names = [str(entry.get("name", "")).replace("%2B", "+") for entry in json.load(handle).get("files", [])]
    return any(name.startswith("torch-%s-" % torch) for name in names)


def _run(command: List[str], what: str, env: Optional[Dict[str, str]] = None) -> str:
    done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env)
    if done.returncode != 0:
        said = [line for line in (done.stderr or done.stdout or "").splitlines() if line.strip()]
        raise RuntimeError("could not %s: %s" % (what, said[-1] if said else "no answer"))
    return done.stdout


def _install(uv: str, python: str, versions: Dict[str, str], lock: Optional[str], runtime_script: Optional[str],
             signed: Optional[str], gpu: bool) -> None:
    """PyTorch, then Ravex and Moonclip, into the template's own ``python``."""
    # Its own packages may be written: uv marks the Pythons it installs as
    # externally managed (since 0.13), and this one is the job's alone.
    # runtime.py, which installs PyTorch into it, passes the same flag
    # (GPU-576).
    install = [uv, "pip", "install", "--python", python, "--break-system-packages"]
    version, _, build = versions["torch"].partition("+")
    if lock and _locked(lock, versions["torch"]):
        say("installing PyTorch %s from the image's lock" % versions["torch"])
        command = [sys.executable, runtime_script or os.path.join(os.path.dirname(__file__), "runtime.py"),
                   "install", "--manifest", lock, "--python", python]
        if signed:
            command += ["--signed", signed]
        if subprocess.run(command, stdin=subprocess.DEVNULL).returncode != 0:
            raise RuntimeError("could not install PyTorch %s" % versions["torch"])
    else:
        # By its local version, which only PyTorch's index of that build has:
        # asked as plain `torch==2.11.0` with the index beside PyPI, uv took
        # PyPI's CUDA build. A machine with no GPU gets the CPU build of any.
        # shortcut: a build the image has no lock of comes from PyTorch's
        # index at every new machine, by version and not by hash; lock it in
        # the image once it is the one most jobs ask for.
        cuda = gpu and re.fullmatch(r"cu[0-9]{3}", build)
        torch, index = (versions["torch"], CUDA_INDEX % build) if cuda else (version + "+cpu", CPU_INDEX)
        say("installing PyTorch %s" % torch)
        t_torch = time.monotonic()
        _run(install + ["--no-cache", "torch==" + torch, "--extra-index-url", index], "install PyTorch %s" % torch)
        say("PyTorch %s installed in %.1f s" % (torch, time.monotonic() - t_torch))
    say("installing Ravex %(ravex)s and Moonclip %(moonclip)s" % versions)
    # What Ravex reads the machine with: CPU and RAM, and the GPUs where there are.
    extra = [PSUTIL] + ([NVIDIA_ML_PY] if gpu else [])
    t_libs = time.monotonic()
    _run(install + ["ravex==" + versions["ravex"], "moonclip==" + versions["moonclip"]] + extra,
         "install Ravex %(ravex)s and Moonclip %(moonclip)s" % versions)
    say("Ravex %(ravex)s and Moonclip %(moonclip)s installed in %(elapsed).1f s" % {
        **versions, "elapsed": time.monotonic() - t_libs})


def ensure(
    template: Dict[str, Any],
    root: str,
    locks: Optional[str] = None,
    runtime_script: Optional[str] = None,
    signed: Optional[str] = None,
    gpu: bool = False,
) -> str:
    """The Python of the template's environment, made first if it is not
    there. ``locks`` is the image's folder of PyTorch locks, one per Python;
    without one PyTorch's CPU build is installed from its index. ``signed``
    is the backend's cache of the locks' wheels, passed to ``runtime.py``."""
    versions = checked(template)
    home = folder(root, versions)
    marker = os.path.join(home, ".smith-ready")
    if os.path.isfile(marker):
        with open(marker, encoding="utf-8") as handle:
            python = json.load(handle)["python"]
        # When it was last used, for the agent that makes room (GPU-620).
        os.utime(marker)
        ready = "libraries ready: Python %(python)s"
        if "torch" in versions:
            ready += ", PyTorch %(torch)s, Ravex %(ravex)s, Moonclip %(moonclip)s"
        say(ready % versions)
        return python
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv is not on this machine; it makes the job's environment")
    bare = "torch" not in versions
    lock = None if bare else lock_for(locks, versions["python"])
    if locks and lock is None and not bare:
        raise RuntimeError("this machine has no PyTorch for Python %s" % versions["python"])
    began = time.monotonic()
    shutil.rmtree(home, ignore_errors=True)
    os.makedirs(home)
    # A Python of its own, so what this template installs is nobody else's.
    py_dir = os.path.join(home, "python")
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=py_dir)
    say("making Python %s" % versions["python"])
    t_py = time.monotonic()
    reused = False
    preinstalled = os.environ.get("SMITH_PREINSTALLED_PYTHONS")
    if preinstalled and os.path.isdir(preinstalled):
        prefix = "cpython-%s." % versions["python"]
        matches = [name for name in os.listdir(preinstalled)
                   if name.startswith(prefix) and os.path.isdir(os.path.join(preinstalled, name))]
        if matches:
            os.makedirs(py_dir, exist_ok=True)
            for name in matches:
                shutil.copytree(os.path.join(preinstalled, name), os.path.join(py_dir, name), symlinks=True)
            reused = True
    if not reused:
        _run([uv, "python", "install", versions["python"]], "install Python %s" % versions["python"], env)
    python = _run([uv, "python", "find", "--managed-python", versions["python"]],
                  "find Python %s" % versions["python"], env).strip().splitlines()[-1]
    say("Python %s ready in %.1f s" % (versions["python"], time.monotonic() - t_py))
    if not bare:
        _install(uv, python, versions, lock, runtime_script, signed, gpu)
    with open(marker, "w", encoding="utf-8") as handle:
        json.dump({"python": python, "template": versions}, handle)
    say("libraries made in %.1f s" % (time.monotonic() - began))
    return python


def release_tree(root: str, ravex: str) -> str:
    """The source of that Ravex release - its examples and benches - fetched
    once from its tag. Only ``examples/`` and ``bench/`` are kept, and only
    regular files inside them: a tarball's links and absolute paths are not
    followed out of the folder."""
    if not _VERSION.fullmatch(ravex):
        raise ValueError("%r is not a Ravex version" % ravex)
    home = os.path.join(root, "_ravex", ravex)
    marker = os.path.join(home, ".smith-ready")
    if os.path.isfile(marker):
        os.utime(marker)
        return home
    shutil.rmtree(home, ignore_errors=True)
    os.makedirs(home)
    say("fetching Ravex %s's examples and benches" % ravex)
    request = urllib.request.Request(RAVEX_SOURCE % ravex, headers={"User-Agent": "smith"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            parts = member.name.split("/", 1)
            if len(parts) != 2 or not member.isfile():
                continue
            inside = parts[1]
            if not inside.startswith(("examples/", "bench/")) or ".." in inside.split("/"):
                continue
            target = os.path.join(home, *inside.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            source = archive.extractfile(member)
            assert source is not None
            with open(target, "wb") as handle:
                shutil.copyfileobj(source, handle)
    open(marker, "w").close()
    return home


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="The environment a job's template asks for.")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("ensure", help="make it if it is not there; print its Python")
    one.add_argument("--template", required=True)
    one.add_argument("--root", required=True)
    one.add_argument("--locks", default=None)
    one.add_argument("--signed", default=None)
    one.add_argument("--gpu", action="store_true")
    one.add_argument("--out", required=True, help="where to write {python}")
    one = sub.add_parser("tree", help="fetch a Ravex release's examples and benches; write where")
    one.add_argument("--ravex", required=True)
    one.add_argument("--root", required=True)
    one.add_argument("--out", required=True, help="where to write {tree}")
    args = parser.parse_args(argv)
    try:
        if args.command == "ensure":
            template = json.loads(args.template)
            python = ensure(template, args.root, args.locks, signed=args.signed, gpu=args.gpu)
            # Its folder's name, which a repository's environment on top of it is named after.
            answer = {"python": python, "flavour": os.path.basename(folder(args.root, checked(template)))}
        else:
            answer = {"tree": release_tree(args.root, args.ravex)}
    except (RuntimeError, ValueError, OSError) as exc:
        say(str(exc))
        return 2
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(answer, handle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
