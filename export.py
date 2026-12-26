"""What is kept of a run that is over: its weights as a file, and one checkpoint.

    python export.py '<json>'

smith runs this with the job's interpreter, whose environment has Moonclip and
PyTorch, as the job's user, once the script has ended and before the job's end
is reported. The one argument is an object:

    store    the run's store on this machine
    models   where in its bucket the weights go, a prefix; none, none are made
    format   "safetensors" or "pt"
    compact  whether to reduce the store to its last checkpoint
    keep     steps to keep all the same
    scratch  a folder on this disk for the file while it is made

Where the bucket is comes from ``RAVEX_STORAGE_*`` and its keys from
``MOONCLIP_S3_*``, as the script had them. The last line printed is an object:
``model``, what was uploaded, and ``dropped``, the steps that went; or
``skipped``, why nothing was done.

**The order is the safety.** The weights are read from the checkpoint that
stays and are in the bucket before anything is dropped, and Moonclip reads that
checkpoint back whole before it drops the others. Whatever fails, fails with
every checkpoint still there.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import zlib
from typing import Any, Dict, List

#: The prefix Ravex keeps its state under in a Moonclip store.
STATE = "ravex"


class Skipped(Exception):
    """Why there is nothing to do for this store. Not a failure."""


def bucket_settings(environ: Any = os.environ) -> Dict[str, Any]:
    return {
        "bucket": environ["RAVEX_STORAGE_BUCKET"],
        "prefix": environ.get("RAVEX_STORAGE_PREFIX", ""),
        "endpoint": environ.get("RAVEX_STORAGE_ENDPOINT"),
        "region": environ.get("RAVEX_STORAGE_REGION"),
        "path_style": environ.get("RAVEX_STORAGE_PATH_STYLE") == "true" or None,
    }


def models_of(tree: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Each model's tensors by parameter name, from the described state."""
    found: Dict[str, Dict[str, Any]] = {}
    for key, group in (tree.get("sharded") or {}).items():
        if group.get("layout") == "per_rank":
            raise Skipped("the model was saved in pieces, one for each GPU (sharded_checkpoints: per_rank)")
        found[key] = group.get("model") or {}
    for key, state in (tree.get("models") or {}).items():
        found.setdefault(key, state)
    # A state dict may hold more than tensors: extra state, None.
    tensors = {key: {name: value for name, value in state.items() if hasattr(value, "dtype")}
               for key, state in found.items()}
    tensors = {key: state for key, state in tensors.items() if state}
    if not tensors:
        raise Skipped("the last checkpoint holds no model")
    return tensors


def file_names(models: List[str], format: str) -> Dict[str, str]:
    """``model.<format>``, or one file a model named after it."""
    if len(models) == 1:
        return {models[0]: "model.%s" % format}
    names: Dict[str, str] = {}
    for index, key in enumerate(models):
        plain = re.sub(r"[^A-Za-z0-9_-]+", "-", key).strip("-")[:60]
        name = "%s.%s" % (plain or "model", format)
        names[key] = name if name not in names.values() else "%s-%d.%s" % (plain or "model", index, format)
    return names


def crc32_of(path: str) -> int:
    """A zip needs it before the file's first byte, so it is taken here once."""
    crc = 0
    with open(path, "rb") as handle:
        while piece := handle.read(1 << 22):
            crc = zlib.crc32(piece, crc)
    return crc


def finish(spec: Dict[str, Any]) -> Dict[str, Any]:
    import moonclip

    if not (hasattr(moonclip, "write_tensors") and hasattr(moonclip.MoonclipManager, "compact")):
        raise Skipped("the run's Moonclip (%s) is too old for it" % moonclip.__version__)
    store = spec["store"]
    if not os.path.exists(os.path.join(store, "manifest.json")):
        if os.path.isdir(os.path.join(store, "rank_0")):
            raise Skipped("the model was saved in pieces, one for each GPU (sharded_checkpoints: per_rank)")
        raise Skipped("the run wrote no checkpoint")
    where = bucket_settings()
    manager = moonclip.MoonclipManager(
        storage_root=store, s3_bucket=where["bucket"], s3_prefix=where["prefix"], s3_endpoint=where["endpoint"],
        s3_region=where["region"] or "us-east-1", s3_path_style=bool(where["path_style"]),
    )
    done: Dict[str, Any] = {}
    if spec.get("format"):
        done["model"] = export(moonclip, manager, spec, where)
    if spec.get("compact"):
        done["dropped"] = manager.compact([int(step) for step in spec.get("keep") or []])
    return done


def export(moonclip: Any, manager: Any, spec: Dict[str, Any], where: Dict[str, Any]) -> Dict[str, Any]:
    newest = manager.describe_latest()
    snapshot = newest["id"]
    raw = manager.load_tensors(snapshot, ["%s._metadata" % STATE])
    models = models_of(moonclip.describe_state_dict(raw)[STATE])
    bucket = moonclip.Bucket(**dict(where, prefix=spec["models"]))
    names = file_names(sorted(models), spec["format"])
    files = []
    scratch = tempfile.mkdtemp(prefix="export-", dir=spec["scratch"])
    try:
        for key, name in names.items():
            path = os.path.join(scratch, name)
            moonclip.write_tensors(manager, snapshot, models[key], path, format=spec["format"],
                                   metadata={"format": "pt"} if spec["format"] == "safetensors" else None)
            size, crc = os.path.getsize(path), crc32_of(path)
            bucket.put_file(name, path)
            # One at a time on the disk: a run's store may have left little.
            os.remove(path)
            files.append({"name": name, "size": size, "crc32": crc})
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    # What an earlier end of this run left under another name or format.
    for old in bucket.list(""):
        if old not in names.values():
            bucket.delete(old)
    return {"step": newest["step"], "format": spec["format"], "files": files}


def main(argv: List[str]) -> int:
    try:
        print(json.dumps(finish(json.loads(argv[1]))))
    except Skipped as why:
        print(json.dumps({"skipped": str(why)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
