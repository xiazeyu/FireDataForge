"""Progress-reporting downloads and atomic zip extraction.

Uses ``tqdm`` with ``disable=None`` (auto-hides on non-TTY stderr) and
``leave=False``; falls back cleanly when ``Content-Length`` is absent.
"""

import os
import re
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile
from typing import Optional

from tqdm import tqdm

from firedataforge.constants import _apply_default_mode

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+)$")


def _parse_content_range(header: str) -> Optional[tuple[int, int, int]]:
    """Parse ``bytes <start>-<end>/<total>`` strictly, returning ``None`` if invalid."""
    m = _CONTENT_RANGE_RE.match((header or "").strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


class _RangeNotHonored(Exception):
    """Internal signal that a server ignored HTTP Range (e.g. returned 200)."""

_USER_AGENT = "FireDataForge/0.1 (+https://github.com/xiazeyu/FireDataForge)"

_CHUNK = 1024 * 1024

# Minimum per-segment size before using parallel HTTP range requests.
_MIN_SPLIT = 8 * 1024 * 1024


def download_to_file(
    url: str,
    dest_path: str,
    *,
    desc: Optional[str] = None,
    timeout: int = 600,
    headers: Optional[dict[str, str]] = None,
    connections: int = 1,
) -> str:
    """Atomically download ``url`` to ``dest_path`` with a tqdm bar (supports parallel HTTP range segments when ``connections > 1``)."""
    parent = os.path.dirname(dest_path) or "."
    os.makedirs(parent, exist_ok=True)
    req_headers = {"User-Agent": _USER_AGENT}
    if headers:
        req_headers.update(headers)
    label = desc or os.path.basename(dest_path)
    fd, tmp = tempfile.mkstemp(
        dir=parent, prefix=f".{os.path.basename(dest_path)}.", suffix=".part"
    )
    os.close(fd)
    try:
        if connections > 1 and _parallel_download(
                url, tmp, req_headers, connections, timeout, label):
            pass  # tmp now holds the complete file
        else:
            _single_download(url, tmp, req_headers, timeout, label)
        _apply_default_mode(tmp)
        os.replace(tmp, dest_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dest_path


def _single_download(
    url: str, tmp: str, req_headers: dict[str, str], timeout: int, label: str,
) -> None:
    """Stream the whole body over one connection into ``tmp``."""
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        full = None
        if getattr(resp, "status", None) == 206:
            # Content-Length only describes the part, so it cannot catch this.
            cr = (resp.headers.get("Content-Range") or "").strip()
            parsed = _parse_content_range(cr)
            if parsed is None or parsed[:2] != (0, parsed[2] - 1):
                raise OSError(
                    f"Unrequested partial response for {url} (Content-Range {cr!r})")
            full = parsed[2]
        raw_cl = resp.headers.get("Content-Length")
        total = int(raw_cl) if raw_cl and raw_cl.isdigit() else None
        written = 0
        with open(tmp, "wb") as fh, tqdm(
            total=total, desc=label,
            unit="B", unit_scale=True, unit_divisor=1024,
            disable=None, leave=False,
        ) as bar:
            while True:
                block = resp.read(_CHUNK)
                if not block:
                    break
                fh.write(block)
                written += len(block)
                bar.update(len(block))
        for expected in (total, full):
            if expected is not None and written != expected:
                raise OSError(
                    f"Incomplete download for {url}: received {written} of {expected} bytes"
                )


def _parallel_download(
    url: str, tmp: str, req_headers: dict[str, str],
    connections: int, timeout: int, label: str,
) -> bool:
    """Fetch ``url`` into ``tmp`` over ``connections`` concurrent range requests.

    Returns ``True`` once ``tmp`` holds the complete file, or ``False`` if the
    server does not support ranges / hides the size / the file is too small --
    signalling the caller to retry over a single stream. A network failure mid
    transfer is raised so the caller's existing fail-soft handling applies.
    """
    total = _probe_size(url, req_headers, timeout)
    if total is None or total < connections * _MIN_SPLIT:
        return False

    seg = total // connections
    ranges = [
        (i * seg, (total - 1 if i == connections - 1 else (i + 1) * seg - 1))
        for i in range(connections)
    ]
    with open(tmp, "wb") as presize:  # pre-size so every segment can seek to its offset
        presize.truncate(total)

    errors: list[Exception] = []
    errors_lock = threading.Lock()
    write_lock = threading.Lock()
    bar_lock = threading.Lock()

    with open(tmp, "r+b") as fh, tqdm(
        total=total, desc=label,
        unit="B", unit_scale=True, unit_divisor=1024,
        disable=None, leave=False,
    ) as bar:
        def worker(start: int, end: int) -> None:
            expected_len = end - start + 1
            try:
                h = dict(req_headers)
                h["Range"] = f"bytes={start}-{end}"
                req = urllib.request.Request(url, headers=h)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", None)
                    if status == 200:
                        raise _RangeNotHonored(
                            f"Server returned HTTP 200 instead of 206 for bytes={start}-{end}"
                        )
                    if status != 206:
                        raise OSError(
                            f"Unexpected HTTP {status} for range bytes={start}-{end}"
                        )
                    cr = (resp.headers.get("Content-Range") or "").strip()
                    parsed_cr = _parse_content_range(cr)
                    if parsed_cr != (start, end, total):
                        raise OSError(
                            f"Mismatched Content-Range {cr!r} (expected 'bytes {start}-{end}/{total}')"
                        )
                    pos = start
                    received = 0
                    while True:
                        block = resp.read(_CHUNK)
                        if not block:
                            break
                        received += len(block)
                        if received > expected_len:
                            raise OSError(
                                f"Segment bytes={start}-{end} exceeded expected {expected_len} bytes"
                            )
                        with write_lock:  # serialise the seek+write pair only
                            fh.seek(pos)
                            fh.write(block)
                        pos += len(block)
                        with bar_lock:
                            bar.update(len(block))
                    if received != expected_len:
                        raise OSError(
                            f"Truncated segment bytes={start}-{end}: got {received} of {expected_len} bytes"
                        )
            except Exception as exc:  # pragma: no cover - network dependent
                with errors_lock:
                    errors.append(exc)

        workers = [
            threading.Thread(target=worker, args=(s, e), daemon=True)
            for s, e in ranges
        ]
        for t in workers:
            t.start()
        for t in workers:
            t.join()

    if errors:
        if all(isinstance(e, _RangeNotHonored) for e in errors):
            return False
        non_range = [e for e in errors if not isinstance(e, _RangeNotHonored)]
        raise (non_range[0] if non_range else errors[0])
    if os.path.getsize(tmp) != total:
        raise OSError(
            f"Downloaded size mismatch for {url}: got {os.path.getsize(tmp)} of {total} bytes"
        )
    return True


def _probe_size(
    url: str, req_headers: dict[str, str], timeout: int,
) -> Optional[int]:
    """Return the total byte size iff the server honours range requests, else ``None``.

    Sends a one-byte range request: a ``206`` with a ``Content-Range`` total means
    ranges work (and gives the size); anything else (``200``, error, missing total)
    means we should not attempt a segmented download.
    """
    h = dict(req_headers)
    h["Range"] = "bytes=0-0"
    req = urllib.request.Request(url, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 206:
                return None
            content_range = resp.headers.get("Content-Range") or ""
    except urllib.error.URLError:
        return None
    if "/" not in content_range:
        return None
    try:
        return int(content_range.rsplit("/", 1)[1])
    except ValueError:
        return None


def extract_member(
    zf: zipfile.ZipFile,
    member: str | zipfile.ZipInfo,
    dest_dir: str,
    rel_path: Optional[str] = None,
) -> str:
    """Extract one file to ``dest_dir`` atomically and return its path.

    ``rel_path`` overrides the member's own path below ``dest_dir``. zipfile only
    checks the CRC once everything is written, so extracting in place would leave
    a corrupt file behind where later runs read it. It is staged beside its final
    place, since a subdirectory of ``dest_dir`` can be a mount of its own.
    """
    name = rel_path or (member if isinstance(member, str) else member.filename)
    # Like zipfile, keep absolute names and ".." below dest_dir.
    parts = [p for p in os.path.splitdrive(name.replace("/", os.sep))[1].split(os.sep)
             if p not in ("", os.curdir, os.pardir)]
    parent = os.path.join(dest_dir, *parts[:-1])
    dest = os.path.join(parent, *parts[-1:])
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".extract-") as tmp:
        os.replace(zf.extract(member, tmp), dest)
    return dest


def extract_zip_with_progress(
    zf: zipfile.ZipFile,
    dest_dir: str,
    *,
    members: Optional[list[str]] = None,
    desc: str = "Extracting",
) -> None:
    """Extract ``members`` (default: all) from an open zip with a byte-level bar.

    A drop-in, progress-reporting replacement for ``ZipFile.extractall`` for the
    large archives FireDataForge unpacks. The bar tracks uncompressed bytes and
    auto-hides on a non-TTY stderr.
    """
    infos = (
        [zf.getinfo(name) for name in members]
        if members is not None else zf.infolist()
    )
    os.makedirs(dest_dir, exist_ok=True)
    total = sum(info.file_size for info in infos) or None
    with tqdm(
        total=total, desc=desc, unit="B", unit_scale=True, unit_divisor=1024,
        disable=None, leave=False,
    ) as bar:
        for info in infos:
            if info.is_dir():
                zf.extract(info, dest_dir)
            else:
                extract_member(zf, info, dest_dir)
            bar.update(info.file_size)
