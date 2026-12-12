"""HRRR near-surface weather via Herbie (AWS), clipped to the task grid.

CONUS fires use HRRR, Alaskan fires HRRR-Alaska; fires outside both domains
(Hawaii, Puerto Rico) have no HRRR and are excluded when the event is resolved
(:func:`hrrr_domain_for`).
"""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Sequence

import numpy as np
import rioxarray  # noqa: F401  (registers the .rio accessor used by clip/reproject)
import xarray as xr
from affine import Affine
from herbie import Herbie
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from tqdm import tqdm

from firedataforge.constants import CACHE_DIR, HERBIE_CACHE_NAME
from firedataforge.schemas import DataLayer, ProcessingTask

xr.set_options(use_new_combine_kwarg_defaults=True)
log = logging.getLogger(__name__)

# HRRR is clipped/reprojected to approximately this resolution (m) rather than the
# 30 m task grid. HRRR's native grid is ~3 km, so resampling an hourly time series
# to 30 m would inflate file size ~250x without adding spatial information. The
# weather layers therefore sit on their own coarser grid, spanning exactly the same
# bounds as the task grid; Each weather layer
# records the nominal value in ``current_resolution`` and the exact per-axis cell
# size in ``note['grid']``.
HRRR_OUTPUT_RESOLUTION = 500


@dataclass(frozen=True)
class HrrrDomain:
    """One HRRR model domain: its Herbie name, native grid and archive span."""

    model: str            # Herbie model name
    label: str            # human-readable name, used as the layers' ``source``
    proj4: str            # native grid projection (sphere of radius 6371229 m)
    first_lon: float      # first (lower-left) grid point, degrees east
    first_lat: float
    nx: int
    ny: int
    dx: float             # grid spacing (m), both axes
    cycle_hours: int      # analyses (fxx=0) exist every ``cycle_hours`` UTC hours
    archive_start: datetime  # first analysis in the public archives

    @property
    def crs(self) -> CRS:
        return CRS.from_proj4(self.proj4)

    def contains(self, lons: Sequence[float], lats: Sequence[float]) -> bool:
        """Whether every lon/lat point lies on this domain's native grid."""
        tr = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        x0, y0 = tr.transform(self.first_lon, self.first_lat)
        xs, ys = tr.transform(list(lons), list(lats))
        x1, y1 = x0 + (self.nx - 1) * self.dx, y0 + (self.ny - 1) * self.dy
        return all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in zip(xs, ys))

    @property
    def dy(self) -> float:
        return self.dx


# Grid definitions as in the GRIB2 headers. HRRR-Alaska only runs every 3 h and
# its archive (AWS, also the only mirror Herbie finds it on) begins 2018-09-17.
HRRR_DOMAINS: tuple[HrrrDomain, ...] = (
    HrrrDomain(
        model="hrrr", label="HRRR via Herbie",
        proj4="+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 "
              "+R=6371229 +units=m +no_defs",
        first_lon=237.280472 - 360.0, first_lat=21.138123,
        nx=1799, ny=1059, dx=3000.0, cycle_hours=1,
        archive_start=datetime(2014, 9, 30)),
    HrrrDomain(
        model="hrrrak", label="HRRR-Alaska via Herbie",
        proj4="+proj=stere +lat_0=90 +lat_ts=60 +lon_0=-135 "
              "+R=6371229 +units=m +no_defs",
        first_lon=185.117126 - 360.0, first_lat=41.612949,
        nx=1299, ny=919, dx=3000.0, cycle_hours=3,
        archive_start=datetime(2018, 9, 17)),
)
HRRR_ARCHIVE_START_DATE = HRRR_DOMAINS[0].archive_start


def hrrr_domain_for(bounds: Sequence[float]) -> Optional[HrrrDomain]:
    """The HRRR domain covering a lon/lat box ``(minx, miny, maxx, maxy)``.

    CONUS HRRR first, then HRRR-Alaska; ``None`` when neither covers the whole
    box (Hawaii, Puerto Rico), i.e. the fire can have no weather layers.
    """
    minx, miny, maxx, maxy = bounds
    lons, lats = [minx, maxx, minx, maxx], [miny, miny, maxy, maxy]
    return next((d for d in HRRR_DOMAINS if d.contains(lons, lats)), None)


def _task_lonlat_bounds(task_info: ProcessingTask) -> tuple[float, float, float, float]:
    """Lon/lat envelope of the task grid (densified edges for curvilinear projections)."""
    tr = Transformer.from_crs(task_info.crs, "EPSG:4326", always_xy=True)
    return tr.transform_bounds(*task_info.bounds, densify_pts=21)


def _weather_grid(
    task_info: ProcessingTask,
    target_resolution: int = HRRR_OUTPUT_RESOLUTION,
) -> tuple[int, int, Affine]:
    """``(height, width, transform)`` of the weather grid over the task bounds."""
    minx, miny, maxx, maxy = task_info.bounds
    width = max(1, round((maxx - minx) / target_resolution))
    height = max(1, round((maxy - miny) / target_resolution))
    transform = Affine.translation(minx, maxy) * Affine.scale(
        (maxx - minx) / width, -(maxy - miny) / height)
    return height, width, transform


def _north_angle(crs: CRS, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """Clockwise angle (rad) of true north from the ``crs`` grid's +y axis."""
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x0, y0 = tr.transform(lons, lats)
    x1, y1 = tr.transform(lons, lats + 1e-3)
    return np.arctan2(np.asarray(x1) - x0, np.asarray(y1) - y0)


def _wind_rotation(task_info: ProcessingTask, domain: HrrrDomain) -> tuple[np.ndarray, np.ndarray]:
    """``(cos, sin)`` per weather-grid cell turning HRRR winds into task-grid winds.

    HRRR's u/v are relative to its own grid (GRIB flag), whose north differs
    from the task grid's by an angle that varies across the domain: under
    1.5 degrees between CONUS HRRR and EPSG:5070, but 14-24 degrees between
    HRRR-Alaska's polar stereographic grid and EPSG:5070 in Alaska. Rotating
    by the difference of the two north angles yields components along the task
    grid's own axes (u toward +x / increasing column, v toward +y / up the
    image), which is what a consumer working on the raster needs.
    """
    height, width, transform = _weather_grid(task_info)
    cols, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    xs, ys = transform * (cols, rows)
    lons, lats = Transformer.from_crs(task_info.crs, "EPSG:4326", always_xy=True).transform(xs, ys)
    lons, lats = np.asarray(lons), np.asarray(lats)
    delta = _north_angle(domain.crs, lons, lats) - _north_angle(CRS.from_user_input(task_info.crs), lons, lats)
    return np.cos(delta), np.sin(delta)


def _rotate_wind(u: np.ndarray, v: np.ndarray,
                 rotation: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Apply :func:`_wind_rotation` to grid-relative ``u``/``v``."""
    cos, sin = rotation
    return u * cos - v * sin, u * sin + v * cos


def clip_hrrr_to_task(
    hrrr_data: xr.Dataset,
    task_info: ProcessingTask,
    target_resolution: int = HRRR_OUTPUT_RESOLUTION,
    grid_crs: Optional[CRS] = None,
) -> xr.Dataset:
    """Clip and reproject HRRR data to match task bounds.

    Transforms HRRR data from its native grid projection (CONUS Lambert
    Conformal Conic or HRRR-Alaska Polar Stereographic) to the task CRS and
    clips to the task bounds.

    The output grid spans exactly ``task_info.bounds``: the cell count is
    ``target_resolution`` rounded to whole cells and the cell size is then the
    extent divided by that count, so ``target_resolution`` is nominal (typically
    within a few percent) and the grid tiles the bounds without remainder.

    Args:
        hrrr_data: HRRR xarray Dataset from Herbie.
        task_info: Task configuration with bounds and CRS.
        target_resolution: Nominal output resolution in meters.
        grid_crs: Native grid CRS (preferred: :attr:`HrrrDomain.crs`). Falls
            back to ``hrrr_data.rio.crs`` when omitted; deliberately avoids
            ``hrrr_data.herbie.crs``, whose CF round-trip drops
            ``latitude_of_projection_origin=90`` for HRRR-Alaska.

    Returns:
        Reprojected and clipped xarray Dataset.
    """

    assert "x" in hrrr_data.dims and "y" in hrrr_data.dims, (
        "HRRR data must have 'x' and 'y' dimensions"
    )
    rio_crs = hrrr_data.rio.crs
    if grid_crs is None:
        assert rio_crs is not None, (
            "HRRR data must have a valid CRS for reprojection"
        )
        crs = CRS.from_user_input(rio_crs)
    else:
        crs = CRS.from_user_input(grid_crs)
        if rio_crs is not None:
            try:
                if CRS.from_user_input(rio_crs) != crs:
                    log.debug(
                        "HRRR dataset rio.crs (%s) differs from domain grid_crs (%s); "
                        "using grid_crs", rio_crs, crs,
                    )
            except Exception:
                pass

    # Transform coordinates from lat/lon to HRRR native projection
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xx, yy = transformer.transform(
        hrrr_data.longitude.values, hrrr_data.latitude.values
    )
    xx = np.asarray(xx, dtype=np.float64)
    yy = np.asarray(yy, dtype=np.float64)

    # Guard against a mismatched CRS: in the true native projection, every row
    # shares the same x vector and every column shares the same y vector.
    x_dev = float(np.max(np.abs(xx - xx[:1, :]))) if xx.size else 0.0
    y_dev = float(np.max(np.abs(yy - yy[:, :1]))) if yy.size else 0.0
    if x_dev > 1.0 or y_dev > 1.0:
        raise ValueError(
            f"HRRR coordinates are not rectilinear under CRS {crs.to_proj4()!r} "
            f"(max deviation x={x_dev:.2f} m, y={y_dev:.2f} m)"
        )

    # Extract 1D axes from the rectilinear grid
    x_coords = xx[0, :]
    y_coords = yy[:, 0]

    # Assign projected coordinates
    hrrr_data = hrrr_data.assign_coords(x=x_coords, y=y_coords)
    hrrr_data = hrrr_data.rio.write_crs(crs)

    # Define output grid.
    height, width, target_transform = _weather_grid(task_info, target_resolution)

    # Reproject and clip
    hrrr_data = hrrr_data.rio.reproject(
        dst_crs=task_info.crs,
        shape=(height, width),
        transform=target_transform,
        resampling=Resampling.bilinear,
    )

    return hrrr_data


def _weather_grid_note(task_info: ProcessingTask, shape: tuple[int, int]) -> dict:
    """Exact cell size of the weather grid, recorded alongside the nominal one.

    Derived the same way a consumer must -- from the shared task bounds and the
    array's own shape (see :class:`firedataforge.schemas.GeoReference`) -- so writing it out
    doubles as an in-code statement of that contract.
    """
    minx, miny, maxx, maxy = task_info.bounds
    height, width = shape
    return {
        'nominal_resolution_m': HRRR_OUTPUT_RESOLUTION,
        'pixel_size_x_m': (maxx - minx) / width,
        'pixel_size_y_m': (maxy - miny) / height,
        'shape': [int(height), int(width)],
    }


def _calculate_rh_from_t_td(t_celsius: np.ndarray, td_celsius: np.ndarray) -> np.ndarray:
    """Calculate relative humidity from temperature and dewpoint temperature.

    Uses the Magnus formula approximation for saturation vapor pressure.

    Args:
        t_celsius: Temperature in Celsius.
        td_celsius: Dewpoint temperature in Celsius.

    Returns:
        Relative humidity as percentage (0-100).
    """
    # Magnus formula constants (for temperatures -40°C to 50°C)
    a = 17.625
    b = 243.04  # °C

    # Saturation vapor pressure ratio
    # RH = 100 * exp((a * Td) / (b + Td)) / exp((a * T) / (b + T))
    rh = 100.0 * np.exp((a * td_celsius) / (b + td_celsius)) / np.exp((a * t_celsius) / (b + t_celsius))

    # Clamp to valid range
    rh = np.clip(rh, 0, 100)

    return rh


# Attempts per hour before recording a gap (transient network errors only).
HRRR_FETCH_ATTEMPTS = 3


def download_hrrr(
    task_info: ProcessingTask,
    cache_dir: str = CACHE_DIR,
    delta_hour: int = 1,
    batch_size: int = 4,
) -> list[DataLayer]:
    """Download HRRR weather data (humidity and wind) for the fire duration.

    Downloads analyses from NOAA's High-Resolution Rapid Refresh model
    including relative humidity (r2) and wind components (u10, v10): hourly
    from CONUS HRRR, or every 3 h from HRRR-Alaska for Alaskan fires
    (:func:`hrrr_domain_for`). Winds are rotated onto the task grid's axes
    (:func:`_wind_rotation`).

    For older HRRR data where RH:2m is not available, relative humidity is
    calculated from 2m temperature (TMP) and 2m dewpoint temperature (DPT)
    using the Magnus formula.

    Args:
        task_info: Task configuration with time range and bounds.
        cache_dir: Cache root for on-the-fly downloads; GRIB files are cached
            under its fixed ``herbie`` subfolder.
        delta_hour: Time interval between downloads in hours (at least the
            domain's cycle, 3 h for HRRR-Alaska).
        batch_size: Number of parallel downloads (default: 4, recommended: 4-8).

    Returns:
        List of DataLayer for r2, u10, and v10 variables.

    Raises:
        ValueError: If no data could be downloaded, or no HRRR domain covers
            the task (event resolution already excludes such fires).

    Note:
        Batch size recommendations:
        - 4: Conservative, lower memory usage, stable on slower connections
        - 8: Good balance of speed and reliability
        - 12+: May hit rate limits or cause memory issues
    """
    log.info(f"Downloading HRRR data for event_id: {task_info.event_id}")

    # GRIB files cache under the fixed ``herbie`` subfolder of the cache root.
    herbie_save_dir = os.path.join(cache_dir, HERBIE_CACHE_NAME)

    domain = hrrr_domain_for(_task_lonlat_bounds(task_info))
    if domain is None:
        raise ValueError(
            f"{task_info.event_id} lies outside every HRRR domain (CONUS, Alaska)")
    archive_start = domain.archive_start

    # Check if the fire event is within HRRR data availability
    if task_info.t_end < archive_start:
        log.warning(
            f"⚠️ Fire event {task_info.event_id} occurred before the {domain.model} "
            f"archive start date. "
            f"Event dates: {task_info.t_start.date()} to {task_info.t_end.date()}, "
            f"{domain.model} archive starts: {archive_start.date()}. "
            f"Skipping HRRR download - no data available for this period."
        )
        return []  # Return empty list instead of raising error

    if task_info.t_start < archive_start:
        log.warning(
            f"⚠️ Fire event {task_info.event_id} starts before {domain.model} archive "
            f"availability. Adjusting start time from {task_info.t_start} to "
            f"{archive_start}. Some early data will be missing."
        )
        effective_t_start = archive_start
    else:
        effective_t_start = task_info.t_start
    # All task times are UTC, HRRR's clock. Analyses exist on whole cycle hours
    # only (every hour; every 3 h for HRRR-Alaska): start at the last cycle at
    # or before t_start, so the first frame is already valid at t_start.
    cycle = domain.cycle_hours
    effective_t_start = effective_t_start.replace(
        hour=effective_t_start.hour - effective_t_start.hour % cycle,
        minute=0, second=0, microsecond=0)
    step = cycle * max(1, -(-delta_hour // cycle))  # delta_hour rounded up to cycles
    rotation = _wind_rotation(task_info, domain)

    # Build list of timestamps to download
    timestamps_iter: list[datetime] = []
    current_time = effective_t_start
    while current_time <= task_info.t_end:
        timestamps_iter.append(current_time)
        current_time += timedelta(hours=step)

    if not timestamps_iter:
        raise ValueError("No time range defined.")

    # Track data gaps
    data_gaps: list[dict] = []

    def _open_hrrr(ts: datetime) -> Herbie:
        """Open the HRRR analysis (``fxx=0``) valid at ``ts``.

        Raises:
            FileNotFoundError: If the analysis is absent from every archive
                (individual HRRR cycles are missing, e.g. ~2% of 2017 hours).
                Such hours are left out of the series and logged as gaps; the
                per-layer timestamp vector lets consumers handle the hole.
        """
        # Herbie's own source search can fail on a dropped connection; let
        # that propagate so the caller retries. Only a search that completes
        # without finding a file is treated as a genuine archive gap.
        H = Herbie(
            ts,
            model=domain.model,
            product='sfc',
            fxx=0,
            save_dir=herbie_save_dir,
            verbose=False,  # Disable verbose for parallel execution
        )
        if not getattr(H, 'grib', None):
            raise FileNotFoundError(f"HRRR analysis for {ts} not found in any archive")
        return H

    def fetch_single_timestamp(ts: datetime) -> dict | None:
        """Fetch HRRR data for one hour, retrying transient failures."""
        last_exc: Optional[Exception] = None
        for attempt in range(HRRR_FETCH_ATTEMPTS):
            try:
                return _fetch_once(ts)
            except FileNotFoundError as exc:  # nothing to retry
                last_exc = exc
                break
            except Exception as exc:  # transient (network / partial read)
                last_exc = exc
                log.debug(f"HRRR fetch {ts} attempt {attempt + 1} failed: {exc}")
        return {'timestamp': ts, 'r2': None, 'u10': None, 'v10': None,
                'r2_error': str(last_exc), 'wind_error': str(last_exc),
                'r2_source': None}

    def _fetch_once(ts: datetime) -> dict:
        """One attempt at fetching all variables for ``ts``.

        Raises on any error so :func:`fetch_single_timestamp` can decide
        whether to retry (transient) or give up (file genuinely missing).
        """
        H = _open_hrrr(ts)
        result: dict = {
            'timestamp': ts,
            'r2': None, 'u10': None, 'v10': None,
            'r2_error': None, 'wind_error': None,
            'r2_source': None,  # Track how RH was obtained
        }

        # Try to get RH directly first
        try:
            ds_rh = H.xarray(":RH:2 m", remove_grib=False)
            ds_rh = clip_hrrr_to_task(ds_rh, task_info, grid_crs=domain.crs)
            result['r2'] = ds_rh.r2.values
            result['r2_source'] = 'direct'
        except Exception as e_rh_direct:
            # Fallback: Calculate RH from temperature and dewpoint
            # This is needed for older HRRR data where RH:2m is not available
            try:
                # Get 2m temperature (in Kelvin)
                ds_t2m = H.xarray(":TMP:2 m", remove_grib=False)
                ds_t2m = clip_hrrr_to_task(ds_t2m, task_info, grid_crs=domain.crs)
                t2m_kelvin = ds_t2m.t2m.values

                # Get 2m dewpoint temperature (in Kelvin)
                ds_dpt = H.xarray(":DPT:2 m", remove_grib=False)
                ds_dpt = clip_hrrr_to_task(ds_dpt, task_info, grid_crs=domain.crs)
                dpt_kelvin = ds_dpt.d2m.values

                # Convert Kelvin to Celsius
                t2m_celsius = t2m_kelvin - 273.15
                dpt_celsius = dpt_kelvin - 273.15

                # Calculate RH using Magnus formula
                result['r2'] = _calculate_rh_from_t_td(t2m_celsius, dpt_celsius)
                result['r2_source'] = 'calculated_from_t_dpt'
                log.debug(f"Calculated RH from T/DPT for {ts}")

            except Exception as e_rh_calc:
                result['r2_error'] = f"Direct: {e_rh_direct}; Calculated: {e_rh_calc}"

        try:
            ds_wind = H.xarray(":(?:UGRD|VGRD):10 m", remove_grib=False)
            ds_wind = clip_hrrr_to_task(ds_wind, task_info, grid_crs=domain.crs)
            result['u10'], result['v10'] = _rotate_wind(
                ds_wind.u10.values, ds_wind.v10.values, rotation)
        except Exception as e_wind:
            result['wind_error'] = str(e_wind)

        if result['r2'] is None and result['u10'] is None:
            # Neither variable decoded: let the caller retry this cycle.
            raise RuntimeError(
                f"r2: {result['r2_error']}; wind: {result['wind_error']}")
        return result

    # Parallel download with progress bar
    results: list[dict] = []

    log.info(f"Downloading {len(timestamps_iter)} HRRR timestamps (batch size: {batch_size})...")

    with ThreadPoolExecutor(max_workers=batch_size) as executor:
        futures = {executor.submit(fetch_single_timestamp, ts): ts for ts in timestamps_iter}

        with tqdm(total=len(timestamps_iter), desc="HRRR Download") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    results.append(result)
                pbar.update(1)

    # Sort results by timestamp to maintain chronological order
    results.sort(key=lambda x: x['timestamp'])

    # Identify and log data gaps
    r2_sources = {'direct': 0, 'calculated_from_t_dpt': 0}
    for r in results:
        ts = r['timestamp']
        has_gap = False
        gap_info = {'timestamp': ts.isoformat(), 'missing': []}

        if r['r2'] is None:
            gap_info['missing'].append('r2')
            gap_info['r2_error'] = r.get('r2_error', 'Unknown error')
            has_gap = True
        else:
            # Track source of RH data
            source = r.get('r2_source', 'unknown')
            if source in r2_sources:
                r2_sources[source] += 1

        if r['u10'] is None:
            gap_info['missing'].append('u10')
            gap_info['missing'].append('v10')
            gap_info['wind_error'] = r.get('wind_error', 'Unknown error')
            has_gap = True

        if has_gap:
            data_gaps.append(gap_info)
            log.warning(f"📊 DATA GAP at {ts}: missing {', '.join(gap_info['missing'])}")

    # Log RH source statistics
    if r2_sources['calculated_from_t_dpt'] > 0:
        log.info(f"📊 RH Data Sources: {r2_sources['direct']} direct, "
                 f"{r2_sources['calculated_from_t_dpt']} calculated from T/DPT")

    # Filter results with at least some data
    valid_results = [r for r in results if r['r2'] is not None or r['u10'] is not None]

    if not valid_results:
        raise ValueError("No HRRR data downloaded.")

    # Build output data structures with per-variable timestamps
    # Each variable gets its own timestamps list to handle partial data gaps
    data_buffer: dict[str, dict] = {
        'r2': {
            'data': [r['r2'] for r in valid_results if r['r2'] is not None],
            'timestamps': [r['timestamp'] for r in valid_results if r['r2'] is not None],
        },
        'u10': {
            'data': [r['u10'] for r in valid_results if r['u10'] is not None],
            'timestamps': [r['timestamp'] for r in valid_results if r['u10'] is not None],
        },
        'v10': {
            'data': [r['v10'] for r in valid_results if r['v10'] is not None],
            'timestamps': [r['timestamp'] for r in valid_results if r['v10'] is not None],
        },
    }

    n_total = len(timestamps_iter)
    n_success = len(valid_results)
    n_gaps = len(data_gaps)

    log.info(f"HRRR Download Summary: {n_success}/{n_total} timestamps successful, {n_gaps} with data gaps")
    log.info(f"  r2: {len(data_buffer['r2']['data'])} samples, "
             f"u10: {len(data_buffer['u10']['data'])} samples, "
             f"v10: {len(data_buffer['v10']['data'])} samples")

    payload = []
    for var_name, var_info in data_buffer.items():
        if var_info['data']:  # Only add if there's data
            note = {'data_gaps': data_gaps} if data_gaps else {}
            note['grid'] = _weather_grid_note(task_info, var_info['data'][0].shape)
            note['hrrr_model'] = domain.model
            note['cadence_hours'] = step
            if var_name in ('u10', 'v10'):
                note['wind_components'] = (
                    "task-grid axes: u toward +x (increasing column), "
                    "v toward +y (up the image)")
            payload.append(DataLayer(
                name=var_name,
                data=var_info['data'],
                timestamps=var_info['timestamps'],
                source=domain.label,
                native_resolution=3000,
                # Weather sits on its own coarser grid, not the 30 m task grid.
                current_resolution=HRRR_OUTPUT_RESOLUTION,
                unit="%" if var_name == 'r2' else "m/s",
                note=note,
            ))
        else:
            log.warning(f"No data collected for {var_name}")

    return payload


def write_data_gap_log(
    task_info: ProcessingTask,
    data_gaps: list[dict],
    output_dir: str = 'output',
) -> None:
    """Write data gap information to a log file.

    Args:
        task_info: Task configuration containing event_id.
        data_gaps: List of data gap records.
        output_dir: Base output directory.
    """
    event_id = task_info.event_id
    output_path = os.path.join(output_dir, event_id)
    os.makedirs(output_path, exist_ok=True)

    log_path = os.path.join(output_path, "data_gaps.json")

    gap_log = {
        'event_id': event_id,
        'generated_at': datetime.now(timezone.utc).isoformat(timespec="seconds"),
        'total_gaps': len(data_gaps),
        'gaps': data_gaps,
    }

    with open(log_path, 'w') as f:
        json.dump(gap_log, f, indent=2)

    log.info(f"Data gap log written to {log_path}")
