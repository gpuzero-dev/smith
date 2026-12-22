"""The files a job needs before its script starts: folders of its bucket,
copied into the folder it runs in.

A backend may name folders of the bucket it hands with a job (the claim's
``inputs``); each file goes where its key says, under the job's own copy of the
repository, as if the script had made it there. Run by the preparer (smith.py)
as the job's user: the names come from a bucket and the folder from a
repository, whose links could point anywhere that user may write and no
further.

The standard library alone, like the agent's own calls: the environment's
bucket client reads an object into memory whole, and a dataset is one file of
gigabytes. So the requests are signed here (AWS Signature Version 4), in their
headers rather than in the URL: R2 refuses a listing whose session token is in
its query. The address is always ``endpoint/bucket/key``, which every service
that speaks S3 takes.

    echo '{"bucket": ..., "folders": [...], ...}' | python inputs.py <folder>
"""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterator, List, Optional, Tuple

#: How many files are read at once, and how many times each is tried.
TRANSFERS = 16
ATTEMPTS = 5
#: Seconds without a byte before a request is given up and made again.
TIMEOUT = 60
_CHUNK = 1 << 20
_AGAIN = (429, 500, 502, 503, 504)


class Bucket:
    """The bucket as the job's claim describes it, read only."""

    def __init__(self, table: Dict[str, Any]) -> None:
        self.bucket = str(table["bucket"])
        self.region = str(table.get("region") or "us-east-1")
        self.endpoint = str(table.get("endpoint") or "https://s3.%s.amazonaws.com" % self.region).rstrip("/")
        if not self.endpoint.startswith(("https://", "http://")):
            raise ValueError("%r is not a bucket's address" % self.endpoint)
        self.access_key, self.secret_key = str(table["access_key"]), str(table["secret_key"])
        self.session_token = table.get("session_token")

    def request(self, key: str, query: Optional[Dict[str, str]] = None, now: Optional[float] = None) -> urllib.request.Request:
        """A GET of ``key``, or of the bucket itself for an empty one, signed."""
        address = urllib.parse.urlsplit(self.endpoint)
        path = address.path + "/" + "/".join(
            urllib.parse.quote(part, safe="~/") for part in ([self.bucket, key] if key else [self.bucket]))
        asked = "&".join("%s=%s" % (urllib.parse.quote(name, safe="~"), urllib.parse.quote(value, safe="~"))
                         for name, value in sorted((query or {}).items()))
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))
        headers = {"host": address.netloc, "x-amz-content-sha256": "UNSIGNED-PAYLOAD", "x-amz-date": stamp}
        if self.session_token:
            headers["x-amz-security-token"] = str(self.session_token)
        names = ";".join(sorted(headers))
        canonical = "\n".join(["GET", path, asked] + ["%s:%s" % (name, headers[name]) for name in sorted(headers)]
                              + ["", names, "UNSIGNED-PAYLOAD"])
        scope = "%s/%s/s3/aws4_request" % (stamp[:8], self.region)
        signed = "\n".join(["AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()])
        secret = ("AWS4" + self.secret_key).encode()
        for part in (stamp[:8], self.region, "s3", "aws4_request"):
            secret = hmac.new(secret, part.encode(), hashlib.sha256).digest()
        signature = hmac.new(secret, signed.encode(), hashlib.sha256).hexdigest()
        headers["Authorization"] = "AWS4-HMAC-SHA256 Credential=%s/%s, SignedHeaders=%s, Signature=%s" % (
            self.access_key, scope, names, signature)
        headers["User-Agent"] = "smith"
        url = "%s://%s%s%s" % (address.scheme, address.netloc, path, "?" + asked if asked else "")
        return urllib.request.Request(url, headers=headers)

    def list(self, folder: str) -> Iterator[Tuple[str, int]]:
        """Every key under ``folder/`` and its size."""
        query = {"list-type": "2", "prefix": folder + "/", "encoding-type": "url"}
        while True:
            page = _tried(lambda: _read(self.request("", query)), folder)
            # Read by its few tags, not as XML: a parser would also take the
            # entities of whoever answers.
            decode = urllib.parse.unquote_plus if "<EncodingType>url</EncodingType>" in page else html.unescape
            for entry in re.findall(r"<Contents>(.*?)</Contents>", page, re.S):
                key, size = re.search(r"<Key>(.*?)</Key>", entry, re.S), re.search(r"<Size>(\d+)</Size>", entry)
                if key and size:
                    yield decode(key.group(1)), int(size.group(1))
            following = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", page, re.S)
            if following is None:
                return
            query["continuation-token"] = html.unescape(following.group(1))


def _read(request: urllib.request.Request) -> str:
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read().decode("utf-8")


def _tried(work: Any, what: str) -> Any:
    """``work()``, again when the bucket or the way there failed; an OSError
    that names ``what`` once it is not worth trying."""
    for attempt in range(ATTEMPTS):
        try:
            return work()
        except urllib.error.HTTPError as exc:
            exc.close()
            why = "the bucket answered %d" % exc.code
            if exc.code not in _AGAIN:
                break
        except OSError as exc:
            why = str(getattr(exc, "reason", exc))
        if attempt + 1 < ATTEMPTS:
            time.sleep(min(2 ** attempt, 10))
    raise OSError("%s: %s" % (what, why))


def _inside(root: str, relative: str) -> str:
    """Where a file goes under ``root``; ValueError for a name that leaves it,
    by itself or through a link that is there."""
    if any(part in ("", ".", "..") for part in relative.split("/")) or "\\" in relative or "\0" in relative:
        raise ValueError("the bucket names a file that is not one of a folder: %r" % relative)
    target = os.path.realpath(os.path.join(root, *relative.split("/")))
    if os.path.commonpath([root, target]) != root:
        raise ValueError("%s leads out of the folder the job runs in" % relative)
    return target


def _fetch(bucket: Bucket, key: str, size: int, target: str) -> None:
    """``key`` at ``target``, whole or not at all."""
    os.makedirs(os.path.dirname(target), exist_ok=True)

    def once() -> None:
        handle, partial = tempfile.mkstemp(dir=os.path.dirname(target), prefix=".partial-")
        try:
            with os.fdopen(handle, "wb") as out, urllib.request.urlopen(bucket.request(key), timeout=TIMEOUT) as answer:
                while True:
                    chunk = answer.read(_CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                if out.tell() != size:
                    raise OSError("%d bytes came of %d" % (out.tell(), size))
            # As the script that made it would have left it.
            os.chmod(partial, 0o644)
            os.replace(partial, target)
        except BaseException:
            os.unlink(partial)
            raise

    # shortcut: one stream a file, so a single huge one takes as long as one
    # connection does; read it in ranges when that is seen to hold a GPU.
    _tried(once, key)


def copy(bucket: Bucket, folders: List[str], root: str, say: Any = print) -> Tuple[int, int]:
    """Every file of ``folders`` under ``root``, by its path in its folder: how
    many, and their bytes. Of two at the same path the later folder's is
    kept, as if the scripts had run in that order, and it is said."""
    root = os.path.realpath(root)
    wanted: Dict[str, Tuple[str, str, int]] = {}
    for folder in folders:
        found = 0
        for key, size in bucket.list(folder):
            relative = key[len(folder) + 1:]
            # A key that ends so is a folder somebody wrote down.
            if not relative or relative.endswith("/"):
                continue
            found += 1
            target = _inside(root, relative)
            if target in wanted:
                say("%s is in %s and in %s: the second is used" % (relative, wanted[target][0], folder))
            wanted[target] = (folder, key, size)
        if not found:
            say("%s has no files" % folder)
    with ThreadPoolExecutor(max_workers=TRANSFERS) as pool:
        list(pool.map(lambda item: _fetch(bucket, item[1][1], item[1][2], item[0]), wanted.items()))
    return len(wanted), sum(size for _, _, size in wanted.values())


def main() -> int:
    table = json.load(sys.stdin)
    since = time.monotonic()
    try:
        files, size = copy(Bucket(table), table["folders"], sys.argv[1], lambda line: print("[smith]", line, flush=True))
    except (OSError, ValueError) as exc:
        print("[smith] the files the job needs were not copied: %s" % exc, flush=True)
        return 1
    print("[smith] copied %d files the job needs, %.1f MB, in %.1f s" % (files, size / 1e6, time.monotonic() - since), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
