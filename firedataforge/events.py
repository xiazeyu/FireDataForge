"""Event resolution: fire-list reading/building, MTBS lookup order, and the
ProcessingTask (grid + active-burning window)."""

import contextlib
import csv
import logging
import math
import os
import tempfile
import threading
from datetime import datetime, timedelta
from typing import Any, Iterator, Optional, TextIO

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

import geopandas as gpd
import pandas as pd
from shapely import wkt as shapely_wkt
from shapely.geometry import box
from tqdm import tqdm

from firedataforge.config import find_feds_firelists, metadata_priority
from firedataforge.constants import (
    CACHE_DIR, DEFAULT_FIRE_WINDOW_DAYS,
    DEFAULT_FIRELIST_CACHE, FEDS_DIR, _apply_default_mode,
)
from firedataforge.sources.feds import (
    center_longitude, feds_label_to_utc, find_event_gpkg, get_fire_progression_dates,
    get_perimeter_bounds, get_perimeter_hull_wkt,
    index_event_gpkgs, read_perimeter_gdf,
)
from firedataforge.sources.mtbs import PROVISIONAL_IA, iter_all_events, query_mtbs
from firedataforge.sources.weather import hrrr_domain_for
from firedataforge.schemas import FireEvent, ProcessingTask

log = logging.getLogger(__name__)


FIRELIST_FIELDS = ["Event_ID", "Year", "Ig_Date", "Ted", "Incid_Name", "Fire_Type",
                   "Asmnt_Type", "BurnBndAc", "IrwinID", "Map_ID",
                   "lon0", "lat0", "lon1", "lat1"]

# Memoized fire lists: path -> (mtime, records).
_firelist_memo: dict[str, tuple[float, dict[str, dict]]] = {}


def _maybe_dt(value: Any) -> Optional[datetime]:
    """Parse a value to ``datetime``, returning ``None`` for blanks/NaN/garbage."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        ts = pd.to_datetime(value)
        return None if pd.isna(ts) else ts.to_pydatetime()
    except (ValueError, TypeError):
        return None


class OutsideHrrrCoverage(ValueError):
    """The fire lies outside every HRRR domain, so it is excluded.

    CONUS HRRR and HRRR-Alaska cover the 49 continental states; Hawaii and
    Puerto Rico fires would have no weather layers and are not processed.
    """


def local_midnight_to_utc(day: datetime, lon: float) -> datetime:
    """UTC time of the local midnight that starts calendar date ``day`` at ``lon``.

    MTBS ignition dates are local calendar dates. Local time is taken as solar
    time (``lon/15`` h, rounded to the hour), within about an hour of the civil
    time zone -- close enough for a window that spans the whole ignition day.
    """
    midnight = datetime.combine(day.date(), datetime.min.time())
    return midnight + timedelta(hours=math.floor(0.5 - lon / 15.0))


def _read_firelist_csv(path: Optional[str]) -> dict[str, dict]:
    """Read any fire-list CSV into ``{event_id: record}``, keyed by Event ID.

    Handles both the bundled example list (``...,tst,ted,lon0,lon1,lat0,lat1``)
    and the self-built cache (``...,Ig_Date,Ted,...,lon0,lat0,lon1,lat1``). Columns
    are read by name, so column order does not matter. ``t_start`` comes from
    ``Ig_Date``/``tst``; ``t_end`` from ``Ted``/``ted`` when present. The released
    FEDS-MTBS GeoPackage fire list is read separately by :func:`_read_firelist_geo`.
    """
    if not path or not os.path.exists(path):
        return {}
    mtime = os.path.getmtime(path)
    cached = _firelist_memo.get(path)
    if cached and cached[0] == mtime:
        return cached[1]

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    has = set(df.columns)
    records: dict[str, dict] = {}
    for _, row in df.iterrows():
        event_id = str(row["Event_ID"])
        name = row.get("Incid_Name")
        acres = row.get("BurnBndAc")
        ig = row.get("Ig_Date") if "Ig_Date" in has else row.get("tst")
        ted = row.get("Ted") if "Ted" in has else (row.get("ted") if "ted" in has else None)
        try:
            bounds = (float(row["lon0"]), float(row["lat0"]),
                      float(row["lon1"]), float(row["lat1"]))
        except (KeyError, ValueError, TypeError):
            bounds = None
        records[event_id] = {
            "event_id": event_id,
            "name": event_id if pd.isna(name) else str(name),
            "year": int(row["Year"]),
            "acres": 0 if pd.isna(acres) else int(acres),
            "t_start": _maybe_dt(ig),
            "t_end": _maybe_dt(ted),
            "bounds": bounds,
        }
    _firelist_memo[path] = (mtime, records)
    return records


def _year_from_event_id(event_id: str) -> Optional[int]:
    """Recover the fire year from an MTBS Event ID (``...YYYYMMDD``)."""
    try:
        year = int(event_id[-8:-4])
    except (ValueError, IndexError):
        return None
    return year if 1900 <= year <= 2100 else None


def _read_firelist_geo(path: str) -> dict[str, dict]:
    """Read the released FEDS-MTBS fire list (a GeoPackage of MTBS final perimeters).

    The published ``fireslist_FEDS25MTBS_2012-2024.geojson`` is a GeoPackage whose
    attributes are the MTBS metadata (``Event_ID``, ``Incid_Name``, ``BurnBndAc``,
    ``Ig_Date``) and whose geometry is each fire's final MTBS perimeter. Unlike the
    example CSV it carries no FEDS ``tst``/``ted`` and no explicit bbox columns, so:

    * ``bounds`` is each feature's perimeter envelope, read with
      :func:`pyogrio.read_bounds` (no geometry load -- fast and low-memory). The
      list is in EPSG:4269 (NAD83), whose <2 m offset from EPSG:4326 is negligible
      next to the AOI buffer, so the values are used directly as lon/lat.
    * ``t_start`` is ``Ig_Date`` and ``year`` is derived from it (or the Event ID).
    * ``t_end`` is left ``None`` -- it is supplied by the per-fire GeoPackage
      progression (or the fallback window) in :func:`_resolve_fire_event`.
    """
    mtime = os.path.getmtime(path)
    cached = _firelist_memo.get(path)
    if cached and cached[0] == mtime:
        return cached[1]

    import warnings

    import pyogrio

    # The released list is named ``.geojson`` but is actually a GeoPackage, which
    # makes GDAL emit a benign "non conformant file extension" RuntimeWarning. Read
    # every attribute field (no geometry -- fast) so a renamed optional column never
    # breaks the read; only ``Event_ID`` is required.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*non conformant file extension.*")
        attrs = pyogrio.read_dataframe(path, read_geometry=False, fid_as_index=True)
        fids, bounds = pyogrio.read_bounds(path)  # bounds[(xmin,ymin,xmax,ymax), n]
    if "Event_ID" not in attrs.columns:
        log.warning(f"{path} has no Event_ID column; ignoring this fire list")
        _firelist_memo[path] = (mtime, {})
        return {}
    bbox_by_fid = {
        int(f): (float(bounds[0, i]), float(bounds[1, i]),
                 float(bounds[2, i]), float(bounds[3, i]))
        for i, f in enumerate(fids)
    }

    records: dict[str, dict] = {}
    for fid, row in attrs.iterrows():
        event_id = str(row["Event_ID"])
        ig = _maybe_dt(row.get("Ig_Date"))
        year = (ig.year if ig else None) or _year_from_event_id(event_id)
        if year is None:
            continue
        name = row.get("Incid_Name")
        acres = row.get("BurnBndAc")
        records[event_id] = {
            "event_id": event_id,
            "name": event_id if (name is None or pd.isna(name)) else str(name),
            "year": int(year),
            "acres": 0 if (acres is None or pd.isna(acres)) else int(acres),
            "t_start": ig,
            "t_end": None,
            "bounds": bbox_by_fid.get(int(fid)),
        }
    _firelist_memo[path] = (mtime, records)
    return records


def _read_firelist(path: Optional[str]) -> dict[str, dict]:
    """Read a fire list into ``{event_id: record}``, dispatching on file type.

    GeoPackage/GeoJSON lists (the released FEDS-MTBS summary) go through
    :func:`_read_firelist_geo`; everything else is parsed as CSV.
    """
    if not path or not os.path.exists(path):
        return {}
    if path.lower().endswith((".geojson", ".gpkg")):
        return _read_firelist_geo(path)
    return _read_firelist_csv(path)


def read_feds_firelist(feds_dir: str = FEDS_DIR) -> dict[str, dict]:
    """Read and merge local FEDS-MTBS fire lists, or ``{}`` if none is present.

    Loads every matching fire list from :func:`find_feds_firelists` in priority
    order: the released full list (``fireslist_FEDS25MTBS_2012-2024.geojson`` /
    ``.gpkg``) forms the base, and ``fireslist_examples.csv`` overlays its eight
    curated entries (carrying exact ``ted`` dates) without shadowing the rest of
    the archive.
    """
    merged: dict[str, dict] = {}
    for path in find_feds_firelists(feds_dir):
        merged.update(_read_firelist(path))
    return merged


def _read_fire_cache(path: Optional[str] = DEFAULT_FIRELIST_CACHE) -> dict[str, dict]:
    """Read the self-built offline MTBS fire-list cache, or ``{}`` if absent."""
    return _read_firelist_csv(path)


def _resolve_fire_event(
    event_id: str, record: dict, cache_dir: str = CACHE_DIR
) -> FireEvent:
    """Build a UTC :class:`FireEvent` (bounds: gpkg > fire-list > MTBS; t_end: gpkg > record > fallback)."""
    year = int(record["year"])
    t_start = record.get("t_start") or datetime(year, 1, 1)
    t_end = record.get("t_end")
    bounds = record["bounds"]
    aoi_wkt = None
    t_end_estimated = False

    gpkg_path = find_event_gpkg(event_id, year, cache_dir=cache_dir)
    if gpkg_path is not None:
        # Read the perimeter once; FEDS growth window and extent supersede fire-list bbox/end date.
        perimeter_gdf = read_perimeter_gdf(gpkg_path)
        t_start, t_end = get_fire_progression_dates(
            event_id, year, gpkg_path=gpkg_path, perimeter_gdf=perimeter_gdf)
        bounds = get_perimeter_bounds(
            event_id, year, gpkg_path=gpkg_path, perimeter_gdf=perimeter_gdf) or bounds
        aoi_wkt = get_perimeter_hull_wkt(
            event_id, year, gpkg_path=gpkg_path, perimeter_gdf=perimeter_gdf)
    else:
        # Convert local ignition date and FEDS end label to UTC at fire longitude.
        if bounds is not None:
            lon = center_longitude(bounds[0], bounds[2])
            t_start = local_midnight_to_utc(t_start, lon)
            if t_end is not None:
                t_end = feds_label_to_utc(t_end, lon)
        if t_end is None:
            t_end = t_start + timedelta(days=DEFAULT_FIRE_WINDOW_DAYS)
            t_end_estimated = True
            log.warning(
                f"No end date for {event_id} (no FEDS perimeter GeoPackage and no "
                f"fire-list end date); estimating t_end = t_start + "
                f"{DEFAULT_FIRE_WINDOW_DAYS} days ({t_start.date()} -> "
                f"{t_end.date()}). FEDS-derived perimeter/fireline layers will be "
                f"skipped."
            )

    if bounds is not None and hrrr_domain_for(bounds) is None:
        raise OutsideHrrrCoverage(
            f"{event_id} lies outside HRRR coverage (CONUS and Alaska); fires in "
            f"Hawaii and Puerto Rico have no weather layers and are excluded")

    return FireEvent(
        event_id=event_id,
        name=str(record["name"]),
        year=year,
        acres_burned=int(record["acres"]),
        t_start=t_start,
        t_end=t_end,
        bounds=bounds,
        aoi_wkt=aoi_wkt,
        t_end_estimated=t_end_estimated,
    )


def _firelist_row(record: dict) -> dict:
    """Flatten a metadata record into a fire-list cache CSV row."""
    minx, miny, maxx, maxy = record["bounds"]
    ig = record.get("t_start")
    ted = record.get("t_end")
    return {
        "Event_ID": record["event_id"],
        "Year": record["year"],
        "Ig_Date": ig.strftime("%Y-%m-%d") if ig else "",
        "Ted": ted.strftime("%Y-%m-%d %H:%M:%S") if ted else "",
        "Incid_Name": record.get("name", ""),
        "Fire_Type": record.get("fire_type", ""),
        "Asmnt_Type": record.get("asmnt_type", ""),
        "BurnBndAc": record.get("acres", 0),
        "IrwinID": record.get("irwinid", ""),
        "Map_ID": record.get("map_id", ""),
        "lon0": minx, "lat0": miny, "lon1": maxx, "lat1": maxy,
    }


_firelist_locks: dict[str, threading.RLock] = {}


def _firelist_lock(path: str) -> threading.RLock:
    """Reentrant per-path lock serializing the writers of one fire list in this process."""
    return _firelist_locks.setdefault(os.path.abspath(path), threading.RLock())


@contextlib.contextmanager
def _process_lock(directory: str) -> Iterator[None]:
    """Exclude other processes that write fire lists in ``directory``. Not reentrant.

    Locks the directory itself, so there is no lock file to leave behind. Without
    ``fcntl`` (Windows) or on a file system that refuses the lock, such as NFS, only the
    threads of this process are serialized.
    """
    fd = None
    if fcntl is not None:
        try:
            fd = os.open(directory, os.O_RDONLY)
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as exc:
            log.debug(f"Cannot lock {directory} against other processes: {exc}")
            if fd is not None:
                os.close(fd)
                fd = None
    try:
        yield
    finally:
        if fd is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)  # closing is not enough if a child inherited it
            os.close(fd)


@contextlib.contextmanager
def _replace_firelist(path: str, locked: bool = False) -> Iterator[TextIO]:
    """Write a new version of ``path``, swapped in whole so readers never see part of it.

    ``locked``: the caller already holds the :func:`_process_lock`.
    """
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    with _firelist_lock(path):
        fd, tmp = tempfile.mkstemp(dir=parent, prefix=f".{os.path.basename(path)}.", suffix=".part")
        try:
            with os.fdopen(fd, "w", newline="") as fh:
                yield fh
            _apply_default_mode(tmp)
            # An append in another process must not write back a list it read before this.
            with contextlib.nullcontext() if locked else _process_lock(parent):
                os.replace(tmp, path)
            _firelist_memo.pop(path, None)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


def _append_to_firelist_cache(
    event_id: str, record: dict, path: str = DEFAULT_FIRELIST_CACHE
) -> None:
    """Append a single resolved event to the offline fire-list cache.

    Creates the file (with header) on first write and skips events already
    present, so the cache grows incrementally as new IDs are resolved live.
    """
    if record.get("bounds") is None:
        return
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    with _firelist_lock(path), _process_lock(parent):
        if event_id in _read_firelist_csv(path):
            return
        with _replace_firelist(path, locked=True) as fh:
            writer = csv.DictWriter(fh, fieldnames=FIRELIST_FIELDS)
            if os.path.exists(path):
                with open(path, newline="") as src:
                    old = src.read()
                fh.write(old)
                if not old.endswith("\n"):  # hand-edited file
                    fh.write("\r\n")
            else:
                writer.writeheader()
            writer.writerow(_firelist_row(record))


def build_firelist(
    out_path: str = DEFAULT_FIRELIST_CACHE,
    year_min: Optional[int] = None,
) -> str:
    """Download the full MTBS fire list (+ Provisional IA) to ``out_path``.

    Pages through the entire MTBS Burned Area Boundaries archive (~30k fires,
    ~30 s) and writes the offline cache used to resolve any event ID without a
    network round-trip. End dates (``Ted``) are filled from local FEDS
    GeoPackages where present, otherwise left blank.
    """
    with _replace_firelist(out_path) as fh:
        count = _write_firelist(fh, year_min)
    log.info(f"Wrote {count} events to {out_path}")
    return out_path


def _write_firelist(fh, year_min: Optional[int]) -> int:
    seen: set[str] = set()
    count = 0
    # Local files only: thousands of fires must not be fetched on demand. Index them
    # once up front; find_event_gpkg() would walk the whole archive for every fire.
    gpkg_index = index_event_gpkgs()
    with tqdm(
        desc="MTBS fire list", unit=" fires", disable=None, leave=False
    ) as bar:
        writer = csv.DictWriter(fh, fieldnames=FIRELIST_FIELDS)
        writer.writeheader()
        for record in iter_all_events(year_min=year_min):
            event_id = record["event_id"]
            if event_id in seen:
                continue
            seen.add(event_id)
            gpkg = gpkg_index.get(event_id)
            if gpkg and record.get("t_end") is None:
                try:
                    # Stored as a FEDS label, like the released list's
                    # ``ted``; _resolve_fire_event converts it to UTC.
                    _, record["t_end"] = get_fire_progression_dates(
                        event_id, int(record["year"]), gpkg_path=gpkg,
                        perimeter_gdf=read_perimeter_gdf(gpkg, utc=False),
                        log_level=logging.DEBUG)
                except Exception:
                    pass
            writer.writerow(_firelist_row(record))
            count += 1
            bar.update(1)
            # The live bar already shows the running count; on a non-TTY (where
            # the bar is auto-disabled) fall back to the periodic INFO log.
            if bar.disable and count % 2000 == 0:
                log.info(f"  {count} events fetched...")
        for event_id, meta in PROVISIONAL_IA.items():
            if event_id in seen or (year_min and meta["year"] < year_min):
                continue
            writer.writerow(_firelist_row({"event_id": event_id, **meta}))
            seen.add(event_id)
            count += 1
            bar.update(1)
    return count


def get_fire_info(
    event_id: str,
    firelist_cache: Optional[str] = DEFAULT_FIRELIST_CACHE,
    use_mtbs_api: bool = True,
    update_cache: bool = True,
    cache_dir: str = CACHE_DIR,
) -> FireEvent:
    """Resolve a :class:`FireEvent` for ``event_id``.

    Metadata priority follows ``metadata_priority()`` (default ``feds > mtbs > live``),
    falling back to a local/range-fetched FEDS GeoPackage alone. When a GeoPackage is
    available, its perimeter extent and growth window always supersede fire-list values.
    """
    for source in metadata_priority():
        if source == "feds":
            record = read_feds_firelist().get(event_id)
            if record is not None and record.get("bounds") is not None:
                log.info(f"Resolved {event_id} from the FEDS25MTBS fire list")
                return _resolve_fire_event(event_id, record, cache_dir=cache_dir)

        elif source == "mtbs":
            record = _read_fire_cache(firelist_cache).get(event_id)
            if record is not None and record.get("bounds") is not None:
                log.info(
                    f"Resolved {event_id} from the offline fire-list cache "
                    f"({firelist_cache})")
                return _resolve_fire_event(event_id, record, cache_dir=cache_dir)

        elif source == "live" and use_mtbs_api:
            record = query_mtbs(event_id)
            if record is not None:
                log.info(
                    f"Resolved {event_id} from the live MTBS / Provisional IA service")
                if update_cache and firelist_cache:
                    try:
                        _append_to_firelist_cache(event_id, record, firelist_cache)
                    except Exception as exc:  # pragma: no cover - best effort
                        log.warning(
                            f"Could not append {event_id} to {firelist_cache}: {exc}")
                return _resolve_fire_event(event_id, record, cache_dir=cache_dir)

    # Fallback: drive the run from the FEDS GeoPackage alone (no fire name).
    year = _year_from_event_id(event_id)
    if year is not None and find_event_gpkg(event_id, year, cache_dir=cache_dir) is not None:
        log.info(
            f"Resolved {event_id} from its FEDS GeoPackage (no fire-list metadata; "
            f"name defaults to the Event ID)")
        record = {
            "event_id": event_id, "name": event_id, "year": year,
            "acres": 0, "t_start": None, "t_end": None, "bounds": None,
        }
        return _resolve_fire_event(event_id, record, cache_dir=cache_dir)

    raise RuntimeError(
        f"Cannot resolve {event_id}: none of the enabled metadata sources "
        f"({' > '.join(metadata_priority())}) has it -- FEDS-MTBS fire list, offline "
        f"MTBS cache ({firelist_cache}), live MTBS service -- and no FEDS GeoPackage "
        f"is available. Re-run `python main.py --setup` to enable more sources, build "
        f"the offline list with `python main.py --build-firelist`, or verify the "
        f"Event ID at https://www.mtbs.gov/."
    )


# Regional default Albers CRSs (--crs overrides both).
DEFAULT_CRS = "EPSG:5070"   # NAD83 / Conus Albers
ALASKA_CRS = "EPSG:3338"    # NAD83 / Alaska Albers


def _in_area_of_use(crs: str, lon: float, lat: float) -> bool:
    """Whether ``lon``/``lat`` lies in ``crs``'s area of use (antimeridian-aware)."""
    from pyproj import CRS

    west, south, east, north = CRS.from_user_input(crs).area_of_use.bounds
    in_lon = west <= lon <= east if west <= east else (lon >= west or lon <= east)
    return in_lon and south <= lat <= north


def default_crs_for(bounds: tuple[float, float, float, float]) -> str:
    """Default target CRS for a fire with lon/lat ``bounds``.

    :data:`ALASKA_CRS` when the fire's centre is in Alaska, else
    :data:`DEFAULT_CRS`.
    """
    lon, lat = center_longitude(bounds[0], bounds[2]), (bounds[1] + bounds[3]) / 2.0
    return ALASKA_CRS if _in_area_of_use(ALASKA_CRS, lon, lat) else DEFAULT_CRS


def validate_projected_crs(crs: str) -> None:
    """Raise ``ValueError`` unless ``crs`` is projected with both horizontal axes in metres."""
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    try:
        crs_obj = CRS.from_user_input(crs)
    except CRSError as exc:
        raise ValueError(f"Unrecognized target CRS {crs!r}: {exc}") from exc

    hint = ("Use a projected, metre-based CRS -- the defaults EPSG:5070 "
            "(CONUS Albers) / EPSG:3338 (Alaska Albers), a UTM zone, or similar.")
    if not crs_obj.is_projected:
        kind = "geographic (degree-based)" if crs_obj.is_geographic else "not projected"
        raise ValueError(
            f"Target CRS {crs!r} is {kind}; FireDataForge needs a projected, "
            f"metre-based CRS because --resolution and --buffer are in metres "
            f"(the grid snaps the projected bounds to whole multiples of the "
            f"resolution). {hint}"
        )
    # A compound CRS lists its vertical axis too, whose unit is irrelevant here.
    horizontal = crs_obj.sub_crs_list[0] if crs_obj.is_compound else crs_obj
    axes = horizontal.axis_info[:2]
    if len(axes) != 2 or any(ax.unit_conversion_factor != 1.0 for ax in axes):
        listed = ", ".join(sorted({ax.unit_name for ax in axes if ax.unit_name})) or "unknown"
        raise ValueError(
            f"Target CRS {crs!r} is projected but its axis units are {listed}, "
            f"not metres; --resolution and --buffer are in metres. {hint}"
        )


def get_task_info(
    fire_info: FireEvent,
    resolution: int = 30,
    buffer: int = 600,
    crs: Optional[str] = None,
    cache_dir: str = CACHE_DIR,
    aoi_mode: str = "tight",
) -> ProcessingTask:
    """Build a :class:`ProcessingTask` by projecting bounds, buffering, and snapping to ``resolution``.

    ``cache_dir`` is unused and only kept for existing callers: everything about the
    FEDS GeoPackage was settled when ``fire_info`` was resolved.
    """
    if resolution <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")
    if buffer < 0:
        raise ValueError(f"buffer must be non-negative, got {buffer}")
    if crs is None:
        crs = default_crs_for(fire_info.bounds)
    validate_projected_crs(crs)
    if aoi_mode not in ("tight", "bbox"):
        raise ValueError(
            f"Unknown aoi_mode {aoi_mode!r}; expected 'tight' (grid built from the "
            f"fire's true projected perimeter) or 'bbox' (legacy lon/lat envelope).")

    use_tight = aoi_mode == "tight" and fire_info.aoi_wkt is not None
    if use_tight:
        # Project perimeter hull first, then expand arithmetically by buffer.
        aoi = gpd.GeoSeries([shapely_wkt.loads(fire_info.aoi_wkt)],
                            crs=fire_info.crs).to_crs(crs)
        p_minx, p_miny, p_maxx, p_maxy = aoi.total_bounds
        t_minx, t_miny = p_minx - buffer, p_miny - buffer
        t_maxx, t_maxy = p_maxx + buffer, p_maxy + buffer
    else:
        if aoi_mode == "tight":
            log.info(
                f"No perimeter geometry for {fire_info.event_id}; building the grid "
                f"from its lon/lat bounding box instead (aoi_mode=bbox). The box is "
                f"all that is known about this fire's extent.")
        # LEGACY PATH
        minx, miny, maxx, maxy = fire_info.bounds
        bbox_poly = box(minx, miny, maxx, maxy)
        bounds_gs = gpd.GeoSeries([bbox_poly], crs=fire_info.crs)
        bounds_proj = bounds_gs.to_crs(crs)

        bounds_proj = bounds_proj.buffer(buffer)

        t_minx, t_miny, t_maxx, t_maxy = bounds_proj.total_bounds

    target_bounds = (
        math.floor(t_minx / resolution) * resolution,
        math.floor(t_miny / resolution) * resolution,
        math.ceil(t_maxx / resolution) * resolution,
        math.ceil(t_maxy / resolution) * resolution
    )

    width = max(1, int((target_bounds[2] - target_bounds[0]) / resolution))
    height = max(1, int((target_bounds[3] - target_bounds[1]) / resolution))

    return ProcessingTask(
        event_id=fire_info.event_id,
        name=fire_info.name,
        year=fire_info.year,
        t_start=fire_info.t_start,
        t_end=fire_info.t_end,
        resolution=resolution,
        bounds=target_bounds,
        shape=(height, width),
        crs=crs,
        t_end_estimated=fire_info.t_end_estimated,
        buffer=buffer,
        aoi_mode="tight" if use_tight else "bbox",
    )
