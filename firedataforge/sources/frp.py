"""VIIRS Fire Radiative Power: FIRMS/firepix loaders and a mass-preserving
Gaussian splat, confined to the fire perimeter when there is one."""

import fnmatch
import json
import logging
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from io import StringIO
from typing import Literal, Optional

import numpy as np
import pandas as pd
from pyproj import Transformer
from tqdm import tqdm

from firedataforge.config import _firms_map_key
from firedataforge.constants import (
    CACHE_DIR, DEFAULT_FIREPIX_DIR, DEFAULT_FIRMS_DIR,
    FIREPIX_CACHE_NAME, FIRMS_API_BASE, FIRMS_API_MAX_DAYS,
    FIRMS_API_SOURCES, FIRMS_CACHE_NAME, FIRMS_FILE_PATTERNS, FIRMS_USECOLS,
    _apply_default_mode,
)
from firedataforge.errors import LayerUnavailable
from firedataforge.schemas import DataLayer, ProcessingTask
from firedataforge.sources.feds import (
    FEDS_HALF_STEP, FEDS_OVERPASS_HOURS, feds_label_to_utc, feds_longitude,
    feds_times_to_utc, find_event_gpkg,
)

log = logging.getLogger(__name__)

# Module-level caches (avoid re-reading large CSVs across events).
_firms_cache: dict = {}
_firepix_cache: dict = {}
_cache_lock = threading.Lock()
_firms_path_locks: dict[str, threading.Lock] = {}

_FIRMS_META_SCHEMA = 3
_FIRMS_RETRY_ATTEMPTS = 3
_FIRMS_RETRY_BACKOFF_S = 1.0


def _lock_for_path(path: str) -> threading.Lock:
    """Return a per-path lock serializing concurrent FIRMS cache fetches."""
    key = os.path.abspath(path)
    with _cache_lock:
        lock = _firms_path_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _firms_path_locks[key] = lock
        return lock


def _frp_window(task_info: ProcessingTask) -> tuple[datetime, datetime]:
    """UTC window of VIIRS detections that belong to the event's FEDS steps.

    ``t_start``/``t_end`` are the UTC stamps of the first and last perimeter
    steps, but a step's detections spread a couple of hours either side of its
    stamp (several satellites and orbits), so the window is widened by half a
    step: the first and last overpasses are kept whole, and no detection from
    the step before or after is let in.
    """
    return task_info.t_start - FEDS_HALF_STEP, task_info.t_end + FEDS_HALF_STEP


def _atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    """Write ``df`` to ``path`` atomically (unique tmp + rename) to avoid races."""
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=f".{os.path.basename(path)}.", suffix=".part")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        _apply_default_mode(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _atomic_write_json(obj: dict, path: str) -> None:
    """Write ``obj`` as JSON to ``path`` atomically (unique tmp + rename)."""
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=f".{os.path.basename(path)}.", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh)
        _apply_default_mode(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _to_naive_utc(dt: datetime) -> datetime:
    """Normalize a datetime (naive UTC or tz-aware) to naive UTC for comparison."""
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _firms_cache_covers(meta_path: str, requested: dict, eps: float = 1e-6) -> bool:
    """True if a cached FIRMS slice is verified complete and covers ``requested``.

    Requires ``complete: true``, matching ``sources``, and a ``fetched_at``
    timestamp at least 1 day past the requested window end (so in-progress or
    near-real-time fires whose ``t_end`` is today/future are always refreshed).
    """
    try:
        with open(meta_path) as fh:
            cached = json.load(fh)
        if not isinstance(cached, dict) or cached.get("schema") != _FIRMS_META_SCHEMA:
            return False
        if cached.get("complete") is not True:
            return False
        if cached.get("sources") != requested.get("sources"):
            return False
        req_start = _to_naive_utc(datetime.fromisoformat(requested["t_start"]))
        req_end = _to_naive_utc(datetime.fromisoformat(requested["t_end"]))
        cached_start = _to_naive_utc(datetime.fromisoformat(cached["t_start"]))
        cached_end = _to_naive_utc(datetime.fromisoformat(cached["t_end"]))
        fetched_raw = cached.get("fetched_at")
        if not fetched_raw:
            return False
        fetched_at = _to_naive_utc(datetime.fromisoformat(fetched_raw))
        # Do not freeze a cache fetched before the requested window closed
        # (+1 day margin for NRT latency / UTC day rollover).
        if fetched_at < req_end + timedelta(days=1):
            return False
        spatial = (
            requested["min_lon"] >= cached["min_lon"] - eps
            and requested["min_lat"] >= cached["min_lat"] - eps
            and requested["max_lon"] <= cached["max_lon"] + eps
            and requested["max_lat"] <= cached["max_lat"] + eps
        )
        temporal = req_start >= cached_start and req_end <= cached_end
        return spatial and temporal
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _fetch_firms_area(
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    t_start: datetime,
    t_end: datetime,
    map_key: str,
) -> pd.DataFrame:
    """Fetch FIRMS active-fire points for a bounding box and date range.

    Streams only the requested slice from the NASA FIRMS Area API instead of
    downloading the full archive. The Area API limits each request to a 5-day
    window, so longer events are fetched in consecutive chunks; standard
    processing (archive) and near-real-time sources are both queried and merged.

    Raises:
        LayerUnavailable: If the API rejects the MAP_KEY (non-retryable).
        RuntimeError: If any chunk/source fails after retries so callers never
            cache partial or failed fetches as complete.
    """
    area = f"{min_lon:.6f},{min_lat:.6f},{max_lon:.6f},{max_lat:.6f}"
    start_date = t_start.date()
    today_utc = datetime.now(timezone.utc).date()
    end_date = min(t_end.date(), today_utc)
    if start_date > end_date:
        return pd.DataFrame(columns=FIRMS_USECOLS)

    frames: list[pd.DataFrame] = []
    cur = start_date
    while cur <= end_date:
        span = min(FIRMS_API_MAX_DAYS, (end_date - cur).days + 1)
        for source in FIRMS_API_SOURCES:
            url = f"{FIRMS_API_BASE}/{map_key}/{source}/{area}/{span}/{cur.isoformat()}"
            text: Optional[str] = None
            last_err: Optional[str] = None
            for attempt in range(_FIRMS_RETRY_ATTEMPTS):
                try:
                    with urllib.request.urlopen(url, timeout=120) as resp:
                        text = resp.read().decode("utf-8", "replace")
                    last_err = None
                    break
                except urllib.error.HTTPError as e:
                    last_err = f"HTTP {e.code} ({e.reason})"
                    retryable = e.code == 429 or 500 <= e.code < 600
                    log.warning(
                        f"FIRMS API HTTP {e.code} for {source} {cur}: {e.reason}"
                    )
                    if retryable and attempt + 1 < _FIRMS_RETRY_ATTEMPTS:
                        retry_after = None
                        if e.headers is not None:
                            raw_ra = e.headers.get("Retry-After")
                            if raw_ra is not None:
                                try:
                                    retry_after = max(0.0, min(float(raw_ra), 30.0))
                                except ValueError:
                                    retry_after = None
                        delay = (
                            retry_after
                            if retry_after is not None
                            else _FIRMS_RETRY_BACKOFF_S * (2 ** attempt)
                        )
                        time.sleep(delay)
                        continue
                    break
                except urllib.error.URLError as e:
                    last_err = f"URLError ({e.reason})"
                    log.warning(
                        f"FIRMS API request failed for {source} {cur}: {e.reason}"
                    )
                    if attempt + 1 < _FIRMS_RETRY_ATTEMPTS:
                        time.sleep(_FIRMS_RETRY_BACKOFF_S * (2 ** attempt))
                        continue
                    break

            if last_err is not None or text is None:
                # Fail fast on the first failed chunk so we do not amplify
                # requests (or trigger cascading 429 rate limits) on later chunks.
                raise RuntimeError(
                    f"FIRMS API fetch failed for {source} {cur}: "
                    f"{last_err or 'no response'}"
                )

            header = text.lstrip().split("\n", 1)[0].lower()
            if "latitude" not in header or "longitude" not in header:
                snippet = text.strip()[:200]
                lower = snippet.lower()
                if "invalid" in lower and ("map_key" in lower or "key" in lower):
                    raise LayerUnavailable(
                        f"FIRMS API rejected MAP_KEY: {snippet}"
                    )
                log.warning(
                    f"FIRMS API returned a non-data response for {source} {cur}: "
                    f"{snippet}"
                )
                raise RuntimeError(
                    f"FIRMS API returned non-CSV response for {source} {cur}: {snippet}"
                )

            try:
                df = _read_firms_slice(StringIO(text))
            except ValueError as exc:
                raise RuntimeError(f"Malformed FIRMS response for {source} {cur}: {exc}") from exc
            if len(df):
                frames.append(df)
        cur = cur + timedelta(days=span)

    if not frames:
        # Legitimate 200 header-only responses: empty-but-typed so cached CSV round-trips.
        return pd.DataFrame(columns=FIRMS_USECOLS)
    return pd.concat(frames, ignore_index=True)


def _satellites_per_overpass(
    df: pd.DataFrame, lon: float, x: np.ndarray, y: np.ndarray,
    task: ProcessingTask, mask: Optional[np.ndarray] = None,
) -> pd.Series:
    """Number of satellites that detected the fire in each point's half-day.

    S-NPP and NOAA-20 fly the same orbit ~50 min apart, so both measure the same
    fire in each half-day. FRP is a power: adding the two doubles it. Dividing
    every detection by this count makes a half-day's total the mean of what each
    satellite saw, the same quantity the S-NPP-only firepix archive gives, and a
    satellite that was down does not pull the mean towards zero.
    """
    if df["Satellite"].nunique() <= 1:
        return pd.Series(1, index=df.index)
    # Match the 375 m splat's truncated kernel, including partially clipped
    # footprints. Buffer-only detections must not dilute the in-grid power.
    sigma = 375.0 / (2 * task.resolution)
    radius = int(np.ceil(3 * sigma))
    px = (np.asarray(x) - task.bounds[0]) / task.resolution
    py = (task.bounds[3] - np.asarray(y)) / task.resolution
    rows, cols = np.round(py), np.round(px)
    h, w = task.shape
    contributes = ((cols >= -radius) & (cols < w + radius)
                   & (rows >= -radius) & (rows < h + radius))
    if mask is not None:
        reach_sq = max(sigma, np.sqrt(0.5)) ** 2
        for i in np.flatnonzero(contributes):
            r, c = int(rows[i]), int(cols[i])
            top, left = max(0, r - radius), max(0, c - radius)
            rr, cc = np.nonzero(mask[top:r + radius + 1, left:c + radius + 1])
            dist_sq = (rr + top + 0.5 - py[i]) ** 2 + (cc + left + 0.5 - px[i]) ** 2
            contributes[i] = np.any(dist_sq <= reach_sq)
    half_day = _overpass_groups(df["t"], lon, 12)
    satellites = df["Satellite"].where(contributes)
    return satellites.groupby(half_day).transform("nunique").clip(lower=1)


def _firms_add_time(df: pd.DataFrame) -> pd.DataFrame:
    """Add a parsed datetime column ``t`` from FIRMS acq_date/acq_time.

    Drops the source acq_date/acq_time columns. Works for both the bundled
    archive CSVs and the Area API response, which share the FIRMS_USECOLS schema.
    """
    df = df.copy()
    hhmm = df["acq_time"].astype(str).str.zfill(4)
    df["t"] = pd.to_datetime(
        df["acq_date"].astype(str) + " " + hhmm.str[:2] + ":" + hhmm.str[2:],
        format="%Y-%m-%d %H:%M",
    )
    return df.drop(columns=["acq_date", "acq_time"])


def _read_firms_slice(source) -> pd.DataFrame:
    """Validate each API chunk and cached slice, including header-only CSVs."""
    df = pd.read_csv(source, dtype={"acq_time": str})
    missing = set(FIRMS_USECOLS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing FIRMS columns: {sorted(missing)}")
    df = df[FIRMS_USECOLS].copy()
    if df.empty:
        return df
    if df.isna().any().any() or not df["acq_time"].str.fullmatch(r"[0-9]{1,4}").all():
        raise ValueError("Incomplete FIRMS row or invalid acquisition time")
    for column in ("latitude", "longitude", "frp"):
        df[column] = pd.to_numeric(df[column], errors="raise")
        if not np.isfinite(df[column]).all():
            raise ValueError(f"Nonfinite FIRMS {column}")
    if _firms_add_time(df)["t"].isna().any():
        raise ValueError("Invalid FIRMS timestamp")
    return df


def _firms_archives(firms_dir: str) -> list[str]:
    """Discover local archive and near-real-time VIIRS CSVs in stable order."""
    try:
        with os.scandir(firms_dir) as entries:
            return sorted({e.name for e in entries if e.is_file()
                           and any(fnmatch.fnmatchcase(e.name, p) for p in FIRMS_FILE_PATTERNS)})
    except FileNotFoundError:
        return []


def clear_frp_cache() -> None:
    """Clear cached FIRMS and Firepix data to free memory.

    Call this when done processing fires or when memory is needed.
    """
    _firms_cache.clear()
    _firepix_cache.clear()
    log.info("Cleared FIRMS and Firepix cache")


def _get_perimeter_masks_from_data(
    perimeter_data: DataLayer,
) -> tuple[list[np.ndarray], list[datetime]]:
    """Extract observed perimeter masks and timestamps from DataLayer.

    Raises:
        ValueError: If ``perimeter_data`` contains synthetically interpolated
            frames (which blend future perimeters and would leak future
            information into FRP masking).
    """
    if (perimeter_data.note or {}).get("interpolate"):
        raise ValueError(
            "Refusing to mask FRP with an interpolated burn_perimeter layer "
            "(synthetic frames blend future perimeters). Pass the uninterpolated "
            "observed perimeter layer instead."
        )
    if len(perimeter_data.data) == 0:
        raise LayerUnavailable("No observed perimeter frames for FRP masking")
    masks = [mask.astype(bool) for mask in perimeter_data.data]
    timestamps = perimeter_data.timestamps or []
    return masks, timestamps


def _get_perimeter_mask_for_time(
    target_time: datetime,
    perimeter_masks: list[np.ndarray],
    perimeter_timestamps: list[datetime],
) -> Optional[np.ndarray]:
    """Get the appropriate perimeter mask for a given time.

    Returns the most recent perimeter that is <= target_time.

    Args:
        target_time: Target timestamp.
        perimeter_masks: List of perimeter masks.
        perimeter_timestamps: List of perimeter timestamps.

    Returns:
        Perimeter mask or None if no suitable mask found.
    """
    if not perimeter_masks:
        return None

    best_mask = None
    best_time = None

    for mask, ts in zip(perimeter_masks, perimeter_timestamps):
        if ts <= target_time:
            if best_time is None or ts > best_time:
                best_mask = mask
                best_time = ts

    return best_mask


def _load_firms_data(
    task_info: ProcessingTask,
    firms_dir: str = DEFAULT_FIRMS_DIR,
    buffer_deg: float = 0.01,
    cache_dir: str = CACHE_DIR,
) -> pd.DataFrame:
    """Load FIRMS data for fires from 2025 onwards (and any fire without firepix).

    Filters FIRMS data by spatial and temporal bounds defined in ProcessingTask.

    When the FIRMS_MAP_KEY environment variable is set, only the AOI + date
    window is streamed from the NASA FIRMS Area API (no full-archive download)
    and cached per-event under the cache root's fixed ``FIRMS`` subfolder
    (``<cache_dir>/FIRMS/``). Otherwise any user-placed full-archive CSVs in
    ``firms_dir`` (``datasets/FIRMS/``) are used as a fallback.

    Args:
        task_info: Task configuration with bounds and time range.
        firms_dir: Directory holding optional user-placed FIRMS archive CSVs.
        buffer_deg: Buffer in degrees to add around bounds for spatial filtering.
        cache_dir: Cache root for on-the-fly downloads; streamed FIRMS slices
            are cached under its fixed ``FIRMS`` subfolder.

    Returns:
        DataFrame with columns [Lat, Lon, FRP, Confidence, DNFlag, t, Event_ID,
        Satellite].
    """
    log.info(f"Loading FIRMS data for event {task_info.event_id} (year {task_info.year})")

    # Transform bounds from target CRS back to lat/lon using densified edges
    transformer = Transformer.from_crs(task_info.crs, "EPSG:4326", always_xy=True)
    min_lon, min_lat, max_lon, max_lat = transformer.transform_bounds(
        *task_info.bounds, densify_pts=21
    )

    # Add buffer
    min_lon -= buffer_deg
    max_lon += buffer_deg
    min_lat -= buffer_deg
    max_lat += buffer_deg

    # Time bounds: the event's FEDS steps in UTC (FIRMS acq times are UTC).
    t_start, t_end = _frp_window(task_info)

    # Gather candidate source frames (each carrying the FIRMS_USECOLS schema plus
    # a parsed ``t`` column). Prefer streaming the exact slice from the FIRMS Area
    # API when a MAP_KEY is configured; otherwise fall back to the bundled archive
    # CSVs so existing local setups keep working.
    source_frames: list[pd.DataFrame] = []
    map_key = _firms_map_key()

    if map_key:
        # Streaming path: download only this event's bbox + date window and cache
        # the (small) result in the software cache so repeated runs never re-fetch.
        firms_cache_dir = os.path.join(cache_dir, FIRMS_CACHE_NAME)
        cache_path = os.path.join(firms_cache_dir, f"{task_info.event_id}.csv")
        meta_path = os.path.join(firms_cache_dir, f"{task_info.event_id}.meta.json")
        now_utc = datetime.now(timezone.utc)
        requested = {
            "min_lon": min_lon, "min_lat": min_lat,
            "max_lon": max_lon, "max_lat": max_lat,
            "t_start": t_start.isoformat(), "t_end": t_end.isoformat(),
            "sources": list(FIRMS_API_SOURCES),
            "complete": _to_naive_utc(now_utc) >= _to_naive_utc(t_end) + timedelta(days=1),
            "fetched_at": now_utc.isoformat(timespec="seconds"),
            "schema": _FIRMS_META_SCHEMA,
        }
        with _lock_for_path(cache_path):
            raw = None
            if os.path.exists(cache_path) and _firms_cache_covers(meta_path, requested):
                log.info(f"Using cached FIRMS slice: {cache_path}")
                try:
                    raw = _read_firms_slice(cache_path)
                except (OSError, ValueError) as exc:
                    log.warning(f"Invalid FIRMS cache {cache_path}, fetching again: {exc}")
            if raw is None:
                log.info(
                    f"Streaming FIRMS data from Area API for bbox "
                    f"({min_lon:.4f},{min_lat:.4f},{max_lon:.4f},{max_lat:.4f}) "
                    f"{t_start.date()}..{t_end.date()}"
                )
                raw = _fetch_firms_area(
                    min_lon, min_lat, max_lon, max_lat, t_start, t_end, map_key
                )
                os.makedirs(firms_cache_dir, exist_ok=True)
                # Remove any stale sidecar before replacing the CSV so a crash
                # between the two writes cannot pair a new CSV with old meta.
                if os.path.exists(meta_path):
                    os.remove(meta_path)
                _atomic_write_csv(raw, cache_path)
                _atomic_write_json(requested, meta_path)
                log.info(f"  Cached {len(raw):,} FIRMS points to {cache_path}")

        if len(raw):
            source_frames.append(_firms_add_time(raw))
    else:
        # Fallback path: filter the bundled full-archive CSVs.
        for firms_file in _firms_archives(firms_dir):
            filepath = os.path.join(firms_dir, firms_file)
            # Check cache first
            if filepath in _firms_cache:
                log.info(f"Using cached {firms_file} ({len(_firms_cache[filepath]):,} points)")
                df = _firms_cache[filepath]
            else:
                log.info(f"Loading {firms_file} (this may take a moment for large files)...")
                df = _firms_add_time(pd.read_csv(filepath, usecols=FIRMS_USECOLS))

                # Cache for future use
                _firms_cache[filepath] = df
                log.info(f"  Cached {len(df):,} points from {firms_file}")

            source_frames.append(df)

    if not source_frames:
        if not map_key:
            log.warning(
                "No FIRMS source available. Set the FIRMS_MAP_KEY environment "
                "variable to stream from the NASA FIRMS Area API "
                "(https://firms.modaps.eosdis.nasa.gov/api/map_key/), or place "
                f"archive CSVs in {firms_dir}/ ({', '.join(FIRMS_FILE_PATTERNS)})."
            )
        log.warning("No FIRMS data found for the specified bounds and time range")
        return pd.DataFrame(columns=['Lat', 'Lon', 'FRP', 'Confidence', 'DNFlag', 't', 'Event_ID', 'Satellite'])

    # Apply exact spatial + temporal filtering to every source frame.
    all_data = []
    for df in source_frames:
        spatial_mask = (
            (df['latitude'] >= min_lat) &
            (df['latitude'] <= max_lat) &
            (df['longitude'] >= min_lon) &
            (df['longitude'] <= max_lon)
        )
        temporal_mask = (df['t'] >= t_start) & (df['t'] <= t_end)
        filtered = df[spatial_mask & temporal_mask].copy()
        if len(filtered) > 0:
            log.info(f"  Found {len(filtered)} fire points")
            all_data.append(filtered)

    if not all_data:
        log.warning("No FIRMS data found for the specified bounds and time range")
        return pd.DataFrame(columns=['Lat', 'Lon', 'FRP', 'Confidence', 'DNFlag', 't', 'Event_ID', 'Satellite'])

    combined = pd.concat(all_data, ignore_index=True)

    # Remove duplicates (same location and time from different files)
    combined = combined.drop_duplicates(subset=['latitude', 'longitude', 't'])

    # Format output to match Firepix format
    output = pd.DataFrame({
        'Lat': combined['latitude'],
        'Lon': combined['longitude'],
        'FRP': combined['frp'],
        'Confidence': combined['confidence'],
        'DNFlag': combined['daynight'],
        't': combined['t'],
        'Event_ID': task_info.event_id,
        'Satellite': combined['satellite'].astype(str),
    })

    log.info(f"Total FIRMS points loaded: {len(output)}")
    return output


def _load_firepix_data(
    task_info: ProcessingTask,
    firepix_dir: str = DEFAULT_FIREPIX_DIR,
    cache_dir: str = CACHE_DIR,
) -> pd.DataFrame:
    """Load pre-processed firepix data for fires before 2025.

    Returns *every* point for the event, including detections past the active
    window (the archive runs to the MTBS ``Ted``); the caller
    (:func:`process_frp`) applies the ``[t_start, t_end]`` time clip. (Contrast
    :func:`_load_firms_data`, which clips internally.)

    Args:
        task_info: Task configuration with event ID and year.
        firepix_dir: Directory containing Firepix CSV files.
        cache_dir: Cache root for on-the-fly downloads; firepix CSVs pulled from
            the Zenodo archive are cached under its fixed ``FEDS25MTBS/firepix``
            subfolder.

    Returns:
        DataFrame with columns [Lat, Lon, FRP, Confidence, DNFlag, t, Event_ID].
    """
    # Prefer the user archive (datasets/), then the software cache (cache/).
    firepix_cache_dir = os.path.join(cache_dir, FIREPIX_CACHE_NAME)
    filepath = os.path.join(firepix_dir, f"Firepix_{task_info.year}.csv")
    if not os.path.exists(filepath):
        cache_path = os.path.join(
            firepix_cache_dir, f"Firepix_{task_info.year}.csv")
        if not os.path.exists(cache_path):
            # On-demand: range-pull this year's firepix from the FEDS-MTBS Zenodo
            # archive into the cache (fail-soft -> still missing if disabled /
            # offline / absent).
            from firedataforge.remote_archive import maybe_fetch_firepix_year
            maybe_fetch_firepix_year(task_info.year, firepix_cache_dir)
        filepath = cache_path
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Firepix file not found: {filepath}")

    # Check cache first (serialized so parallel day/night threads load once)
    with _cache_lock:
        if filepath in _firepix_cache:
            log.info(f"Using cached firepix data for year {task_info.year}")
            df = _firepix_cache[filepath]
        else:
            log.info(f"Loading firepix data from {filepath}")
            df = pd.read_csv(filepath)
            df["t"] = pd.to_datetime(df["t"])
            _firepix_cache[filepath] = df
            log.info(f"  Cached {len(df):,} firepix points for year {task_info.year}")

    # Filter by event_id
    df = df[df["Event_ID"] == task_info.event_id].copy()

    if df.empty:
        log.warning(f"No firepix data found for event_id: {task_info.event_id}")
        return pd.DataFrame(columns=['Lat', 'Lon', 'FRP', 'Confidence', 'DNFlag', 't', 'Event_ID', 'FedsStep'])

    # Select relevant columns and record the FEDS half-day overpass (00:00 = night,
    # 12:00 = day) before converting ``t`` to UTC. At high latitudes (Alaska
    # summer), solar illumination marks ~13-22% of night-step detections as 'D',
    # so the FEDS label hour is the true overpass identity.
    output = df[['Lat', 'Lon', 'FRP', 'Confidence', 'DNFlag', 't', 'Event_ID']].copy()
    output["FedsStep"] = np.where(output["t"].dt.hour >= 12, "day", "night")

    # Firepix ``t`` is the FEDS half-day label, not an acquisition time: move it
    # to UTC exactly as the perimeter's (same longitude -> identical stamps).
    gpkg_path = find_event_gpkg(task_info.event_id, task_info.year, cache_dir=cache_dir)
    if gpkg_path is None:
        raise FileNotFoundError(
            f"Firepix times for {task_info.event_id} need its FEDS GeoPackage "
            "(for the longitude that converts them to UTC)")
    output["t"] = feds_times_to_utc(output["t"], feds_longitude(gpkg_path))

    log.info(f"Loaded {len(output)} firepix points for event {task_info.event_id}")
    return output


def _gaussian_splat_rasterize(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    bounds: tuple[float, float, float, float],
    shape: tuple[int, int],
    resolution: int,
    source_resolution: float = 375.0,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Rasterize points using Gaussian splatting (mass-preserving).

    Each point's FRP is spread over a Gaussian footprint the size of the source
    sensor's pixel (375 m for VIIRS), with weights normalized to sum to one, so
    per-pixel values are shares of the detection's FRP and the footprint sums to it.

    Without ``mask``, weights are normalized over the whole kernel window, in
    grid or not: a detection near the grid edge contributes only the in-grid
    fraction of its Gaussian mass, and one whose window is off the grid nothing.
    Normalizing over the in-grid part would pile the rest onto the edge cells.

    With ``mask`` (the fire perimeter), weights outside it are zero and the rest
    are normalized, so the detection's full FRP lands inside the perimeter: the
    fire cannot radiate from ground it has not reached, and masking after the
    splat would instead discard that share (13% for a median small fire). A
    detection more than half a sensor pixel from the perimeter is another
    heat source and is dropped.

    Args:
        x: X coordinates in target CRS.
        y: Y coordinates in target CRS.
        values: Values to rasterize (e.g., FRP).
        bounds: Bounding box (minx, miny, maxx, maxy).
        shape: Output shape (height, width).
        resolution: Target pixel resolution in meters.
        source_resolution: Source sensor pixel resolution in meters (default 375m for VIIRS).
        mask: Boolean perimeter mask of ``shape``, or ``None``.

    Returns:
        float32 raster of FRP shares (MW).
    """
    minx, _, _, maxy = bounds
    height, width = shape
    raster = np.zeros(shape, dtype=np.float64)

    # Gaussian sigma in pixels (sigma = source_resolution / 2 = 187.5 m
    # for 375 m VIIRS: ~47% of 2D Gaussian mass lies inside the +/-1 sigma square,
    # ~86.5% within r = 375 m, and ~99.5% within the +/-3 sigma kernel window).
    sigma_pixels = (source_resolution / resolution) / 2.0
    kernel_radius = int(np.ceil(3 * sigma_pixels))
    offsets = np.arange(-kernel_radius, kernel_radius + 1)

    # Farthest a detection may sit from the nearest perimeter cell centre: half a
    # sensor pixel, or half a cell diagonal on grids coarser than that.
    reach_sq = max(source_resolution / 2.0 / resolution, np.sqrt(0.5)) ** 2

    # Fractional pixel coordinates
    px = (np.asarray(x, dtype=float) - minx) / resolution
    py = (maxy - np.asarray(y, dtype=float)) / resolution

    n_dropped = 0
    for pxi, pyi, val in zip(px, py, np.asarray(values, dtype=float)):
        cols = int(np.round(pxi)) + offsets
        rows = int(np.round(pyi)) + offsets
        # Squared distance from the point to each cell centre
        dx_sq = (cols + 0.5 - pxi) ** 2
        dy_sq = (rows + 0.5 - pyi) ** 2
        wx = np.exp(-dx_sq / (2 * sigma_pixels**2))
        wy = np.exp(-dy_sq / (2 * sigma_pixels**2))

        in_c = (cols >= 0) & (cols < width)
        in_r = (rows >= 0) & (rows < height)
        if not (in_c.any() and in_r.any()):
            n_dropped += mask is not None
            continue
        win = (slice(rows[in_r][0], rows[in_r][-1] + 1),
               slice(cols[in_c][0], cols[in_c][-1] + 1))
        weights = np.outer(wy[in_r], wx[in_c])
        total = wy.sum() * wx.sum()

        if mask is not None:
            inside = mask[win]
            dist_sq = np.add.outer(dy_sq[in_r], dx_sq[in_c])
            if not inside.any() or dist_sq[inside].min() > reach_sq:
                n_dropped += 1
                continue
            weights = weights * inside
            total = weights.sum()

        raster[win] += val * weights / total

    if n_dropped:
        log.info(f"Ignored {n_dropped} of {len(px)} detections outside the perimeter")
    return raster.astype(np.float32)


def _rasterize_point_max(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    bounds: tuple[float, float, float, float],
    shape: tuple[int, int],
    resolution: int,
) -> np.ndarray:
    """Per-pixel maximum of raw point values, with no spreading.

    Each point's value is written to the cell it falls in, keeping the maximum on
    collision. Unlike the mass-preserving splat (whose pixels are shares of a
    detection's FRP), this preserves the observed FRP intensity in MW, which is what
    the nearby-max query in :func:`firedataforge.sources.feds.process_fireline_max_frp`
    needs.
    """
    minx, miny, maxx, maxy = bounds
    height, width = shape
    raster = np.zeros(shape, dtype=np.float64)
    col = np.floor((np.asarray(x) - minx) / resolution).astype(int)
    row = np.floor((maxy - np.asarray(y)) / resolution).astype(int)
    inb = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    np.maximum.at(raster, (row[inb], col[inb]), np.asarray(values, float)[inb])
    return raster.astype(np.float32)


def _frp_longitude(task_info: ProcessingTask, cache_dir: str = CACHE_DIR) -> float:
    """Longitude that puts an event's FRP frames on its perimeter's time grid.

    The FEDS perimeter's own (:func:`~firedataforge.sources.feds.feds_longitude`)
    when the event has a GeoPackage, so FRP and perimeter stamps match exactly;
    otherwise the centre of the task bounds.
    """
    gpkg_path = find_event_gpkg(task_info.event_id, task_info.year, cache_dir=cache_dir)
    if gpkg_path is not None:
        return feds_longitude(gpkg_path)
    minx, miny, maxx, maxy = task_info.bounds
    lon, _ = Transformer.from_crs(task_info.crs, "EPSG:4326", always_xy=True).transform(
        (minx + maxx) / 2.0, (miny + maxy) / 2.0)
    return float(lon)


def _overpass_stamp(
    times: pd.Series,
    lon: float,
    time_of_day: Literal['all', 'day', 'night'] = 'all',
) -> datetime:
    """UTC stamp of the overpass nearest ``times`` (their median), on the FEDS grid.

    Candidates are FEDS step stamps (:func:`feds_label_to_utc`; day steps only
    for a day layer, night only for a night one), the grid the perimeter and
    fireline already sit on, so an FRP frame and the perimeter of its overpass
    share one timestamp whatever the source and region: firepix times are on
    the grid already, FIRMS acquisition times (spread over ~2 h, more at high
    latitude) are snapped to it.
    """
    mid = times.median()
    base = mid.normalize() - pd.Timedelta(days=1)
    hours = {'day': (12,), 'night': (0,)}.get(time_of_day, (0, 12))
    stamps = [feds_label_to_utc(base + pd.Timedelta(days=d, hours=h), lon)
              for d in range(3) for h in hours]
    return min(stamps, key=lambda st: abs(pd.Timestamp(st) - mid))


def _overpass_groups(
    t: pd.Series,
    lon: float,
    interval_hours: int,
    time_of_day: Literal['all', 'day', 'night'] = 'all',
) -> pd.Series:
    """Start of the ``interval_hours`` bin holding each UTC time ``t``.

    Bins are laid out in local solar time at ``lon`` so they never cut a VIIRS
    overpass. A day or night layer's bins are centred on its overpass (13:30 /
    01:30 local), the overpass then being as far as possible from either edge
    (12 h for a 24 h bin; high-latitude day passes can spread over 10 h). For
    ``'all'`` the edges sit at 07:30 / 19:30 local, midway between the two
    overpasses. Returned as UTC, like ``t``.
    """
    centre = {'day': FEDS_OVERPASS_HOURS + 12.0, 'night': FEDS_OVERPASS_HOURS}.get(time_of_day)
    start_local = (FEDS_OVERPASS_HOURS + 6.0 if centre is None
                   else centre - interval_hours / 2.0)
    edge = pd.Timedelta(hours=start_local - lon / 15.0)
    return (t - edge).dt.floor(f"{interval_hours}h") + edge


def _rasterize_fire_points(
    df: pd.DataFrame,
    task_info: ProcessingTask,
    perimeter_masks: list[np.ndarray],
    perimeter_timestamps: list[datetime],
    time_interval_hours: int = 12,
    point_max: bool = False,
    time_of_day: Literal['all', 'day', 'night'] = 'all',
    lon: Optional[float] = None,
) -> tuple[list[np.ndarray], list[datetime]]:
    """Rasterize fire points and apply perimeter masking.

    Groups fire points by time intervals and creates FRP rasters using the
    mass-preserving Gaussian splat, or, when ``point_max`` is set, a per-pixel
    maximum of the raw FRP (for ``fireline_max_frp``, which needs true MW intensity).
    Splatted FRP is averaged over the satellites seen in each half-day
    (:func:`_satellites_per_overpass`) when the points name their satellite.

    Args:
        df: DataFrame with fire point data.
        task_info: Task configuration.
        perimeter_masks: List of fire perimeter masks.
        perimeter_timestamps: List of perimeter timestamps.
        time_interval_hours: Time interval for grouping points.
        point_max: If True, keep the per-pixel max raw FRP instead of splatting.
        time_of_day: Overpass the points come from; places the time bins
            (:func:`_overpass_groups`) and frame stamps (:func:`_overpass_stamp`).
        lon: Event longitude for both (:func:`_frp_longitude`); defaults to the
            points' median longitude.

    Returns:
        Tuple of (list of FRP rasters, list of timestamps).
    """
    if df.empty:
        return [], []

    bounds = task_info.bounds
    shape = task_info.shape
    resolution = task_info.resolution

    # Transform point coordinates from lat/lon to target CRS
    transformer = Transformer.from_crs("EPSG:4326", task_info.crs, always_xy=True)
    x, y = transformer.transform(df["Lon"].values, df["Lat"].values)
    df = df.copy()
    df["x"] = np.array(x)
    df["y"] = np.array(y)

    # Group by time intervals laid out in local solar time around the VIIRS
    # overpasses (_overpass_groups). Edges fixed at 00:00 / 12:00 UTC fall in
    # the local afternoon in Alaska and cut its day overpass in two.
    if lon is None:
        lon = float(df["Lon"].median())
    df["time_group"] = _overpass_groups(df["t"], lon, time_interval_hours, time_of_day)
    time_groups = sorted(df["time_group"].unique())

    rasters = []
    timestamps = []

    for tg in tqdm(time_groups, desc="Rasterizing FRP"):
        group = df[df["time_group"] == tg]

        # Stamp the frame with its overpass on the perimeter's time grid
        target_time = _overpass_stamp(group["t"], lon, time_of_day)

        # Guard against stray points belonging to an adjacent 12 h overpass.
        # Firepix stamps sit exactly on the FEDS grid (6 h half-step); FIRMS
        # points are already partitioned into disjoint 12 h local solar windows
        # while feds_label_to_utc rounds to the hour and caps west of 157.5W,
        # so allow +2 h slack on FIRMS to keep valid window-edge detections.
        if time_of_day in ('day', 'night'):
            tol = (
                FEDS_HALF_STEP
                if "FedsStep" in group.columns
                else FEDS_HALF_STEP + timedelta(hours=2)
            )
            in_step = (group["t"] - pd.Timestamp(target_time)).abs() <= tol
            group = group[in_step]
            if group.empty:
                continue

        # FIRMS window-edge slack must never advance a day/night frame
        # into the following FEDS step, even for the latest detection.
        mask_time = (target_time if time_of_day in ("day", "night")
                     else group["t"].max().to_pydatetime() + FEDS_HALF_STEP)
        mask = _get_perimeter_mask_for_time(mask_time, perimeter_masks, perimeter_timestamps)
        if perimeter_masks and mask is None:
            log.warning(f"No observed perimeter at or before {mask_time}, skipping FRP frame")
            continue

        gx, gy, frp = group["x"].values, group["y"].values, group["FRP"].values
        if point_max:
            raster = _rasterize_point_max(gx, gy, frp, bounds, shape, resolution)
            if mask is not None:
                raster = raster * mask.astype(np.float32)
        else:
            if "Satellite" in group.columns:
                counts = _satellites_per_overpass(group, lon, gx, gy, task_info, mask)
                frp = frp / counts.values
            raster = _gaussian_splat_rasterize(
                gx, gy, frp, bounds, shape, resolution, mask=mask)

        rasters.append(raster)
        timestamps.append(target_time)

    return rasters, timestamps


def _load_frp_points(
    task_info: ProcessingTask,
    perimeter_data: Optional[DataLayer] = None,
    time_of_day: Literal['all', 'day', 'night'] = 'all',
    firms_dir: str = DEFAULT_FIRMS_DIR,
    firepix_dir: str = DEFAULT_FIREPIX_DIR,
    cache_dir: str = CACHE_DIR,
) -> pd.DataFrame:
    """Load and filter the VIIRS active-fire points for an event.

    Selects the source (FEDS25MTBS firepix for pre-2025 fires with a perimeter, else
    NASA FIRMS), clips to the task window ``[t_start, t_end]`` widened by half a
    FEDS step (:func:`_frp_window`; all times UTC), and partitions day/night
    overpasses via the FEDS half-day step hour (firepix) or local solar time
    (FIRMS), avoiding high-latitude polar-day ``DNFlag`` leakage. Shared by the
    splatted FRP layers (:func:`process_frp`) and the point-max
    ``fireline_max_frp`` input (:func:`process_fireline_frp_points`).

    Returns a DataFrame with columns ``[Lat, Lon, FRP, Confidence, DNFlag, t, ...]``.
    """
    if perimeter_data is not None and task_info.year < 2025:
        df = _load_firepix_data(task_info, firepix_dir, cache_dir=cache_dir)
    else:
        df = _load_firms_data(task_info, firms_dir, cache_dir=cache_dir)

    if not df.empty:
        t_lo, t_hi = _frp_window(task_info)
        df = df[(df["t"] >= t_lo) & (df["t"] <= t_hi)].copy()
    if time_of_day in ('day', 'night') and not df.empty:
        if "FedsStep" in df.columns:
            # Firepix: partition by the FEDS half-day step label (00:00 night,
            # 12:00 day). Identical to DNFlag on CONUS; prevents Alaska polar-day
            # night detections flagged 'D' from leaking into daytime frames.
            df = df[df["FedsStep"] == time_of_day].copy()
        else:
            # FIRMS: partition by local solar time centered on the nominal VIIRS
            # overpasses (day = [07:30, 19:30), night = [19:30, 07:30) local solar)
            # so high-latitude midnight-sun passes stay separated into day/night.
            lon = _frp_longitude(task_info, cache_dir)
            local_hour = (
                df["t"].dt.hour
                + df["t"].dt.minute / 60.0
                + df["t"].dt.second / 3600.0
                + lon / 15.0
            ) % 24.0
            day_start = FEDS_OVERPASS_HOURS + 6.0   # 07:30 local solar
            day_end = FEDS_OVERPASS_HOURS + 18.0    # 19:30 local solar
            is_day = (local_hour >= day_start) & (local_hour < day_end)
            df = df[is_day if time_of_day == 'day' else ~is_day].copy()
    log.info(f"Loaded {len(df)} FRP points ({time_of_day}) for {task_info.event_id}")
    return df


def process_frp(
    task_info: ProcessingTask,
    perimeter_data: Optional[DataLayer] = None,
    time_interval_hours: int = 12,
    time_of_day: Literal['all', 'day', 'night'] = 'all',
    firms_dir: str = DEFAULT_FIRMS_DIR,
    firepix_dir: str = DEFAULT_FIREPIX_DIR,
    cache_dir: str = CACHE_DIR,
) -> DataLayer:
    """Process VIIRS active-fire points into a rasterized FRP (MW) time series.

    Source selection:
      * With a FEDS perimeter (``perimeter_data`` given), the paper's behavior:
        pre-2025 fires use the bundled FEDS25MTBS firepix archive (which now
        covers 2012-2024), 2025+ fires use the NASA FIRMS Area API, and every
        frame is masked to the perimeter.
      * Without a FEDS perimeter, FRP is sourced from NASA FIRMS for any year and
        left *unmasked* (``perimeter_masked=False`` in the metadata), so the layer
        is still produced when the FEDS archive is absent.

    Rasterization uses a mass-preserving Gaussian splat confined to the
    perimeter (see :func:`_gaussian_splat_rasterize`). FIRMS detections from
    several satellites are averaged, not added, so a frame is comparable with the
    S-NPP-only firepix years (:func:`_satellites_per_overpass`).

    Args:
        task_info: Task configuration (event details, grid, time window).
        perimeter_data: Perimeter DataLayer from :func:`process_feds25mtbs` used for
            masking; ``None`` disables masking and forces the FIRMS source.
        time_interval_hours: Interval for grouping fire points (default 12 hours).
        time_of_day: ``'all'`` (default), ``'day'``, or ``'night'`` -- selected
            by FEDS step hour (firepix) or local solar time (FIRMS).
        firms_dir: Directory containing the FIRMS streaming cache / archive CSVs.
        firepix_dir: Directory containing the FEDS25MTBS firepix CSVs.
        cache_dir: Cache root for on-the-fly FIRMS/firepix downloads (each under
            its own fixed subfolder).

    Either way, frames are restricted to the overpasses of the task window's
    FEDS steps (``[task_info.t_start, task_info.t_end]`` widened by half a step,
    all UTC) so FRP shares the same temporal extent as the perimeter/fireline
    layers. Frame timestamps are UTC acquisition times (FIRMS) or the UTC
    stamps of the FEDS steps (firepix).

    Returns:
        DataLayer named ``frp`` / ``frp_daytime`` / ``frp_nighttime`` with one
        raster per time step, parallel ``timestamps``, ``unit="MW"``, and a
        ``note`` recording the source and whether masking was applied.
    """
    # Determine output name and source suffix based on time_of_day
    if time_of_day == 'day':
        output_name = "frp_daytime"
        source_suffix = " - Day"
        observation_time = "day (VIIRS daytime overpass)"
        log.info(f"Processing DAYTIME FRP for event: {task_info.event_id}")
    elif time_of_day == 'night':
        output_name = "frp_nighttime"
        source_suffix = " - Night"
        observation_time = "night (VIIRS nighttime overpass)"
        log.info(f"Processing NIGHTTIME FRP for event: {task_info.event_id}")
    else:
        output_name = "frp"
        source_suffix = ""
        observation_time = None
        log.info(f"Processing FRP for event: {task_info.event_id}")

    log.info(f"Year: {task_info.year}, Time range: {task_info.t_start} to {task_info.t_end}")

    # Perimeter masks (empty when no FEDS perimeter is provided -> unmasked FRP).
    masked = perimeter_data is not None
    if perimeter_data is not None:
        perimeter_masks, perimeter_timestamps = _get_perimeter_masks_from_data(perimeter_data)
        log.info(f"Using {len(perimeter_masks)} perimeter frames for masking")
    else:
        perimeter_masks, perimeter_timestamps = [], []
        log.info("No FEDS perimeter available; producing unmasked FRP from FIRMS")

    # Load the source-selected, window-clipped, day/night-filtered points. The
    # source string mirrors the selection _load_frp_points applies (firepix for
    # pre-2025 fires with a perimeter, else NASA FIRMS).
    source = (f"FEDS25MTBS Firepix (VIIRS Active Fire){source_suffix}"
              if masked and task_info.year < 2025
              else f"NASA FIRMS (VIIRS Active Fire){source_suffix}")
    df = _load_frp_points(task_info, perimeter_data, time_of_day, firms_dir,
                          firepix_dir, cache_dir=cache_dir)

    n_points = len(df)
    if time_of_day == 'all':
        log.info(f"Total fire points: {n_points}")

    # Build note dictionary
    use_firepix = masked and task_info.year < 2025
    if use_firepix:
        frp_sources = ["FEDS25MTBS_firepix"]
    elif _firms_map_key() is not None:
        frp_sources = list(FIRMS_API_SOURCES)
    else:
        frp_sources = _firms_archives(firms_dir)
    note: dict = {
        "event_id": task_info.event_id,
        "year": task_info.year,
        "n_points": n_points,
        "time_interval_hours": time_interval_hours,
        "rasterization_method": "gaussian_splatting_mass_preserving",
        "satellite_aggregation": "single_satellite" if use_firepix else "mean_over_satellites",
        "perimeter_masked": masked,
        "frp_source_kind": "firepix" if use_firepix else "firms",
        "sources": frp_sources,
        "day_night_method": "feds_step_hour" if use_firepix else "local_solar_time",
    }
    if observation_time:
        note["observation_time"] = observation_time

    if df.empty:
        log.warning(f"No fire points found for {output_name}")
        return DataLayer(
            name=output_name,
            data=[],
            timestamps=[],
            source=source,
            native_resolution=375,
            unit="MW",
            note=note,
        )

    # Rasterize fire points to grid with perimeter masking
    rasters, timestamps = _rasterize_fire_points(
        df, task_info, perimeter_masks, perimeter_timestamps, time_interval_hours,
        time_of_day=time_of_day, lon=_frp_longitude(task_info, cache_dir))

    log.info(f"Created {len(rasters)} time step rasters")

    note["n_perimeter_frames"] = len(perimeter_masks)

    return DataLayer(
        name=output_name,
        data=rasters,
        timestamps=timestamps,
        source=source,
        native_resolution=375,
        unit="MW",
        note=note,
    )


def process_fireline_frp_points(
    task_info: ProcessingTask,
    perimeter_data: Optional[DataLayer] = None,
    firms_dir: str = DEFAULT_FIRMS_DIR,
    firepix_dir: str = DEFAULT_FIREPIX_DIR,
    cache_dir: str = CACHE_DIR,
) -> DataLayer:
    """Per-pixel max raw FRP (MW) time series used as the ``fireline_max_frp`` source.

    One raster per overpass, day and night, split exactly as ``frp_daytime`` and
    ``frp_nighttime`` and stamped on the same grid as the fireline frames, so each
    frame can take the FRP of its own overpass. Same points and perimeters as the
    splatted :func:`process_frp` layers, but each detection keeps its raw FRP at its
    grid cell (max on collision), so the values stay true MW intensities for the
    nearby-max query in :func:`firedataforge.sources.feds.process_fireline_max_frp`.

    Returns a DataLayer named ``frp_points_max`` (not persisted as an output layer).
    """
    if perimeter_data is not None:
        perimeter_masks, perimeter_timestamps = _get_perimeter_masks_from_data(perimeter_data)
    else:
        perimeter_masks, perimeter_timestamps = [], []
    lon = _frp_longitude(task_info, cache_dir)
    frames: list[tuple[datetime, np.ndarray]] = []
    for time_of_day in ('day', 'night'):
        df = _load_frp_points(task_info, perimeter_data, time_of_day, firms_dir,
                              firepix_dir, cache_dir=cache_dir)
        rasters, timestamps = _rasterize_fire_points(
            df, task_info, perimeter_masks, perimeter_timestamps,
            time_interval_hours=24, point_max=True, time_of_day=time_of_day, lon=lon)
        frames.extend(zip(timestamps, rasters))
    frames.sort(key=lambda frame: frame[0])
    return DataLayer(name="frp_points_max", data=[raster for _, raster in frames],
                     timestamps=[stamp for stamp, _ in frames],
                     source="VIIRS Active Fire (per-pixel max)",
                     native_resolution=375, unit="MW")
