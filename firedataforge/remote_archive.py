"""Range-fetch individual fires from the FEDS-MTBS Zenodo zip on demand.

Reads only the remote zip central directory, then range-fetches individual
GeoPackages or firepix CSVs into ``cache/FEDS25MTBS/``. :func:`download_full_feds_archive`
downloads the full ~370 MB zip into ``datasets/``.

Confirmed absence returns ``None``; network failures retry and raise
:class:`ArchiveUnavailable` in :func:`fetch_gpkg` (``maybe_fetch_*`` return
``None``). Set ``FIREDATAFORGE_LAZY_FETCH=0`` to disable on-demand fetching.
"""

import io
import logging
import os
import re
import tempfile
import threading
import time
import urllib.request
import zipfile
from typing import Callable, Optional

from firedataforge.constants import _apply_default_mode

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+)$")

from firedataforge.constants import (
    FEDS_CACHE_DIR, FEDS_DIR, FEDS_MTBS_FIRELIST_NAME, FEDS_MTBS_FIRELIST_URL,
    FEDS_MTBS_YEARS, FEDS_MTBS_ZIP_URL, LAZY_FETCH_DEFAULT,
)
from firedataforge.errors import ArchiveUnavailable
from firedataforge.progress import download_to_file, extract_zip_with_progress

log = logging.getLogger(__name__)

_USER_AGENT = "FireDataForge/0.1 (+https://github.com/xiazeyu/FireDataForge)"

_FETCH_ATTEMPTS = 3
_FETCH_BACKOFF_S = 1.0

# Per-process state, guarded by ``_lock``: one open remote zip (whose central
# directory we read once), a basename->member index, and a set of IDs known to be
# absent so repeated lookups never re-scan or re-hit the network.
_lock = threading.Lock()
_remote_zip: Optional[zipfile.ZipFile] = None
_member_by_basename: dict[str, str] = {}
_absent: set[str] = set()
_lazy_enabled = LAZY_FETCH_DEFAULT


def set_lazy_enabled(enabled: bool) -> None:
    """Toggle on-demand fetching for the whole process, every thread included."""
    global _lazy_enabled
    _lazy_enabled = enabled


def lazy_enabled() -> bool:
    return _lazy_enabled


class _HTTPRangeFile(io.RawIOBase):
    """A seekable, read-only file object backed by HTTP range requests."""

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        # Discover the total size from a one-byte range request (HEAD is not always
        # permitted, but the Content-Range of a range GET always carries the size).
        req = urllib.request.Request(
            url, headers={"Range": "bytes=0-0", "User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cr = resp.headers.get("Content-Range", "")
        self.size = int(cr.rsplit("/", 1)[-1]) if "/" in cr else 0
        if not self.size:
            raise OSError(f"{url} does not report a size via Content-Range")

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n <= 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        expected = end - self.pos + 1
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as resp:
            status = getattr(resp, "status", None)
            if status != 206:
                raise OSError(
                    f"Expected HTTP 206 for range bytes={self.pos}-{end} from {self.url}, got {status}"
                )
            cr = (resp.headers.get("Content-Range") or "").strip()
            m = _CONTENT_RANGE_RE.match(cr)
            if not m or (int(m.group(1)), int(m.group(2)), int(m.group(3))) != (
                self.pos, end, self.size
            ):
                raise OSError(
                    f"Missing or mismatched Content-Range {cr!r} "
                    f"(expected 'bytes {self.pos}-{end}/{self.size}')"
                )
            data = resp.read()
        if len(data) != expected:
            raise OSError(
                f"Incomplete range read bytes={self.pos}-{end}: got {len(data)} of {expected} bytes"
            )
        self.pos += len(data)
        return data


def _get_remote_zip() -> zipfile.ZipFile:
    """Open (once) the remote archive and index its members by basename.

    Caller must hold ``_lock``.
    """
    global _remote_zip
    if _remote_zip is not None:
        return _remote_zip
    zf = zipfile.ZipFile(_HTTPRangeFile(FEDS_MTBS_ZIP_URL))
    _remote_zip = zf
    for name in zf.namelist():
        if not name.endswith("/"):
            _member_by_basename[os.path.basename(name)] = name
    log.info(f"Opened remote FEDS-MTBS archive ({len(_member_by_basename)} files indexed)")
    return zf


def _extract_member(zf: zipfile.ZipFile, member: str, dest_path: str) -> str:
    """Range-extract one zip member to ``dest_path`` atomically. Caller holds ``_lock``."""
    data = zf.read(member)
    parent = os.path.dirname(dest_path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=parent, prefix=f".{os.path.basename(dest_path)}.", suffix=".part"
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        _apply_default_mode(tmp)
        os.replace(tmp, dest_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    log.info(f"Fetched {member} ({len(data)/1024:.0f} KB) -> {dest_path}")
    return dest_path


def _fetch_member(basename: str, preferred: str, dest_for: Callable[[str], str]) -> Optional[str]:
    """Range-extract the archive member called ``basename``; ``None`` if there is none.

    Members resolve by basename so any archive directory layout works, with
    ``preferred`` winning when it exists. ``dest_for`` maps the member name to its
    local path.

    Raises:
        ArchiveUnavailable: If the archive still cannot be read after retries.
    """
    with _lock:
        if basename in _absent:
            return None
        for attempt in range(_FETCH_ATTEMPTS):
            try:
                zf = _get_remote_zip()
                member = (preferred if preferred in zf.NameToInfo
                          else _member_by_basename.get(basename))
                if member is None:
                    _absent.add(basename)
                    return None
                dest = dest_for(member)
                return dest if os.path.exists(dest) else _extract_member(zf, member, dest)
            except Exception as exc:
                log.warning(f"Could not fetch {basename} from {FEDS_MTBS_ZIP_URL} "
                            f"(attempt {attempt + 1}/{_FETCH_ATTEMPTS}): {exc}")
                if attempt + 1 == _FETCH_ATTEMPTS:
                    raise ArchiveUnavailable(
                        f"Could not read {basename} from the FEDS-MTBS archive at "
                        f"{FEDS_MTBS_ZIP_URL}: {exc}") from exc
                time.sleep(_FETCH_BACKOFF_S * 2 ** attempt)
    return None


def fetch_gpkg(
    event_id: str, year: Optional[int] = None, feds_dir: str = FEDS_CACHE_DIR
) -> Optional[str]:
    """Range-fetch ``<event_id>.gpkg`` from the Zenodo archive.

    Drops the fire into the software cache (``feds_dir``, ``cache/FEDS25MTBS/``
    by default), preserving the archive's ``<year>/<event_id>.gpkg`` layout, and
    returns the local path. ``None`` means that the fire is not in the archive or
    that lazy fetching is disabled.

    Raises:
        ArchiveUnavailable: If the archive still cannot be read after retries.
    """
    if not _lazy_enabled:
        return None
    basename = f"{event_id}.gpkg"
    if year is not None:
        dest = os.path.join(feds_dir, str(year), basename)
        if os.path.exists(dest):
            return dest
        # Skip network for years outside the archive.
        if not FEDS_MTBS_YEARS[0] <= year <= FEDS_MTBS_YEARS[1]:
            return None
    return _fetch_member(basename, f"{year}/{basename}",
                         lambda member: os.path.join(feds_dir, member))


def maybe_fetch_gpkg(
    event_id: str, year: Optional[int] = None, feds_dir: str = FEDS_CACHE_DIR
) -> Optional[str]:
    """Fail-soft :func:`fetch_gpkg`: ``None`` also when the archive is unreachable."""
    try:
        return fetch_gpkg(event_id, year, feds_dir)
    except ArchiveUnavailable:
        return None


def maybe_fetch_firepix_year(year: int, firepix_dir: str) -> Optional[str]:
    """Range-fetch ``firepix/Firepix_<year>.csv`` from the Zenodo archive, or ``None``."""
    if not _lazy_enabled:
        return None
    basename = f"Firepix_{year}.csv"
    dest = os.path.join(firepix_dir, basename)
    if os.path.exists(dest):
        return dest
    try:
        return _fetch_member(basename, basename, lambda member: dest)
    except ArchiveUnavailable:
        return None


def _stream_download(
    url: str, dest_path: str, timeout: int = 600, connections: int = 1,
) -> str:
    """Stream ``url`` to ``dest_path`` atomically, with a progress bar."""
    return download_to_file(
        url, dest_path, desc=os.path.basename(dest_path), timeout=timeout,
        connections=connections)


def download_feds_firelist(dest_dir: str = FEDS_DIR) -> Optional[str]:
    """Download the FEDS-MTBS summary fire list into ``dest_dir``.

    Fetches the ~280 MB ``fireslist_FEDS25MTBS_2012-2024.geojson`` -- a separate
    file in the same Zenodo record as the zip (it is **not** inside the zip) --
    used for fully offline event resolution. Skips the download if it already
    exists. Returns the local path, or ``None`` on failure (fail-soft).
    """
    dest = os.path.join(dest_dir, FEDS_MTBS_FIRELIST_NAME)
    if os.path.exists(dest):
        log.info(f"FEDS-MTBS fire list already present at {dest}")
        return dest
    log.info(f"Downloading the FEDS-MTBS fire list from {FEDS_MTBS_FIRELIST_URL}")
    try:
        # Zenodo throttles per connection; two parallel range streams roughly
        # saturate the link instead of crawling at the single-stream ~1 MB/s.
        _stream_download(FEDS_MTBS_FIRELIST_URL, dest, connections=2)
    except Exception as exc:  # pragma: no cover - network dependent
        log.warning(
            f"Could not download the FEDS-MTBS fire list ({exc}); offline event "
            "resolution will fall back to the MTBS fire list / mtbs.gov.")
        return None
    log.info(f"FEDS-MTBS fire list saved to {dest}")
    return dest


def download_full_feds_archive(
    dest_dir: str = FEDS_DIR, include_firelist: bool = False
) -> str:
    """Download and unpack the full ~370 MB ``FEDS25MTBS.zip`` into ``dest_dir``.

    Unpacks all GeoPackages and firepix CSVs for offline use. The separate ~280 MB
    ``fireslist_FEDS25MTBS_2012-2024.geojson`` is only downloaded when
    ``include_firelist=True``. Returns ``dest_dir``.
    """
    os.makedirs(dest_dir, exist_ok=True)
    tmp_zip = os.path.join(dest_dir, "_FEDS25MTBS.zip")
    log.info(f"Downloading the full FEDS-MTBS archive from {FEDS_MTBS_ZIP_URL}")
    try:
        # Two parallel range streams bypass Zenodo's per-connection throttle.
        download_to_file(
            FEDS_MTBS_ZIP_URL, tmp_zip, desc="FEDS-MTBS archive", connections=2)
        with zipfile.ZipFile(tmp_zip) as zf:
            extract_zip_with_progress(zf, dest_dir, desc="Extracting FEDS-MTBS")
    finally:
        if os.path.exists(tmp_zip):
            os.remove(tmp_zip)
    log.info(f"Full FEDS-MTBS archive unpacked into {dest_dir}")
    if include_firelist:
        download_feds_firelist(dest_dir)
    return dest_dir
