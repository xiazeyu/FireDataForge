"""Google Earth Engine layers: 3DEP, GBA, WorldCover, LAI (TC 2020 and HLS SL2P),
Sentinel-2 mosaic, and the derived terrain RGB."""

import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional

import ee
import geemap
import numpy as np
from pyproj import Transformer

from firedataforge.constants import (
    LAI_PEAK_MIN_OBS, LAI_PEAK_N_WINDOWS, LAI_PEAK_WINDOW_DAYS,
    LAI_SOURCE_LEGEND, LAI_WINDOWS_DAYS,
)
from firedataforge.errors import LayerUnavailable
from firedataforge.schemas import DataLayer, ProcessingTask
from firedataforge.sources import sl2p

log = logging.getLogger(__name__)


class GEEProjectNotConfiguredError(Exception):
    """Raised when Google Earth Engine project is not configured."""
    pass


def _ensure_ee_initialized() -> None:
    """Ensure Google Earth Engine is initialized.
    
    Uses the project configured via `earthengine set_project` command.
    Prompts for authentication if needed.
    
    Raises:
        GEEProjectNotConfiguredError: If no GEE project is configured.
    """
    # Use the project persisted during setup (.env / `earthengine set_project`).
    project = os.environ.get("EARTHENGINE_PROJECT", "").strip() or None

    def _init() -> None:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()

    try:
        ee.Number(1).getInfo()
    except Exception:
        log.info("Earth Engine not initialized. Attempting to initialize...")
        try:
            _init()
        except Exception as e:
            error_msg = str(e).lower()
            if "project" in error_msg or "quota" in error_msg or "credentials" in error_msg:
                log.info("Authentication required. A URL will be printed; "
                         "open it, authorize, and paste the code back.")
                # auth_mode="notebook" avoids the gcloud CLI (absent on headless
                # /HPC nodes) and works without a local browser.
                ee.Authenticate(auth_mode="notebook")
                try:
                    _init()
                except Exception as init_error:
                    raise GEEProjectNotConfiguredError(
                        "\n\n" + "="*60 + "\n"
                        "Google Earth Engine project not configured!\n"
                        + "="*60 + "\n\n"
                        "Please set your GEE project by running:\n\n"
                        "    earthengine set_project YOUR-PROJECT-ID\n\n"
                        "To find your project ID:\n"
                        "  1. Go to https://console.cloud.google.com/\n"
                        "  2. Select or create a project with Earth Engine enabled\n"
                        "  3. Copy the project ID from the project selector\n\n"
                        f"Original error: {init_error}\n"
                    ) from init_error
            else:
                raise


# Earth Engine rejects computePixels requests above 48 MiB (50331648 bytes).
# Leave headroom for the response envelope.
GEE_MAX_REQUEST_BYTES = 40 * 1024 * 1024
# Size the strips for the worst case (float64 pixels) so any band type fits.
GEE_WORST_CASE_BYTES_PER_PX = 8
# Strips are halved when Earth Engine reports one of these compute limits ("User
# memory limit exceeded", "Computation timed out"), but never below this height.
GEE_STRIP_TOO_BIG = ("memory limit", "computation timed out")
GEE_MIN_STRIP_ROWS = 32


def _download_processed_image(
    image: ee.Image,
    task_info: ProcessingTask,
    band_name: str
) -> np.ndarray:
    """Download a processed Earth Engine image as a numpy array.
    
    Args:
        image: Earth Engine image to download.
        task_info: Task configuration with bounds and shape.
        band_name: Name of the band to select.
    
    Returns:
        2D numpy array with the downloaded data.
    
    Raises:
        ValueError: If download fails.
    """
    return _download_band(image, task_info, band_name)[0]


def _download_rgb(image: ee.Image, task_info: ProcessingTask) -> list[np.ndarray]:
    """Download the ``R``, ``G`` and ``B`` bands of one Earth Engine image.

    The bands share one expression and so one compute cost: a strip height that
    worked for one band is where the next one starts.
    """
    bands = []
    max_rows = None
    for band in ('R', 'G', 'B'):
        data, max_rows = _download_band(image, task_info, band, max_rows)
        bands.append(data)
    return bands


def _download_band(
    image: ee.Image,
    task_info: ProcessingTask,
    band_name: str,
    max_rows: Optional[int] = None,
) -> tuple[np.ndarray, int]:
    """Download one band in strips of at most ``max_rows`` rows.

    Returns the array and the strip height it ended up with.
    """
    _ensure_ee_initialized()

    log.info(f"Downloading band '{band_name}' via geemap...")

    image = image.select(band_name).reproject(
        crs=task_info.crs,
        scale=task_info.resolution
    )

    # Earth Engine caps a single computePixels request at 48 MiB. Large AOIs
    # (e.g. a 4000 x 2500 px float grid, ~80 MB) are fetched as horizontal
    # strips on the same pixel grid and stitched back together. Compute memory and
    # time are capped separately and depend on the image expression (e.g. a median
    # over hundreds of scenes), so a strip that exceeds them is retried at half height.
    height, width = task_info.shape
    minx, miny, maxx, maxy = task_info.bounds
    res = task_info.resolution
    rows_per_strip = max(1, GEE_MAX_REQUEST_BYTES // (width * GEE_WORST_CASE_BYTES_PER_PX))
    if max_rows is not None:
        rows_per_strip = min(rows_per_strip, max_rows)
    n_strips = -(-height // rows_per_strip)
    if n_strips > 1:
        log.info(f"AOI {height}x{width} exceeds the Earth Engine limits; "
                 f"downloading '{band_name}' in {n_strips} strips")

    strips: list[np.ndarray] = []
    r0 = 0
    while r0 < height:
        r1 = min(r0 + rows_per_strip, height)
        strip_bounds = (minx, maxy - r1 * res, maxx, maxy - r0 * res)
        roi = ee.Geometry.Rectangle(strip_bounds, task_info.crs, False)
        try:
            data = geemap.ee_to_numpy(image, region=roi)
        except Exception as e:
            too_big = any(limit in str(e).lower() for limit in GEE_STRIP_TOO_BIG)
            if too_big and r1 - r0 > GEE_MIN_STRIP_ROWS:
                rows_per_strip = max(GEE_MIN_STRIP_ROWS, (r1 - r0) // 2)
                log.info(f"Earth Engine could not compute '{band_name}' rows {r0}:{r1} "
                         f"({e}); retrying in strips of {rows_per_strip} rows")
                continue
            log.error(f"Error downloading with geemap: {e}")
            raise e
        if data is None:
            raise ValueError("Download failed: geemap returned None.")
        # geemap.ee_to_numpy returns (Height, Width, Bands); squeeze the band axis.
        assert data.ndim == 3 and data.shape[2] == 1
        data = np.squeeze(data, axis=2)
        assert data.shape == (r1 - r0, width), \
            f"Strip rows {r0}:{r1} came back as {data.shape}, expected {(r1 - r0, width)}"
        strips.append(data)
        r0 = r1

    data = strips[0] if len(strips) == 1 else np.concatenate(strips, axis=0)

    log.info(f"Downloaded data shape: {data.shape}")

    assert data.shape == task_info.shape, \
        f"Error: Downloaded data shape {data.shape} does not match expected shape {task_info.shape}"

    return data, rows_per_strip


def download_gee_task(
    task_info: ProcessingTask,
    dataset_name: str,
    imagecollection: str | list[ee.Image],
    band: str,
    resample: Literal['nearest', 'bilinear', 'bicubic'] = 'bilinear',
    source_label: Optional[str] = None,
) -> DataLayer:
    """Download and resample a band from a GEE ImageCollection (or list of ``ee.Image``)."""

    log.info(
        f"Downloading {dataset_name} data for event_id: {task_info.event_id} "
        f"from Google Earth Engine"
    )

    _ensure_ee_initialized()

    label = source_label or (
        imagecollection
        if isinstance(imagecollection, str)
        else f"{len(imagecollection)} ee.Image assets"
    )

    roi = ee.Geometry.Rectangle(task_info.bounds, task_info.crs, False)
    if isinstance(imagecollection, list):
        collection = ee.ImageCollection(imagecollection)
    else:
        collection = ee.ImageCollection(imagecollection).filterBounds(roi)

    if collection.size().getInfo() == 0:
        error_msg = (f"The requested ROI is outside the coverage of {label}. "
                     f"Images found: 0. Bounds: {task_info.bounds}")
        raise ValueError(error_msg)

    native_proj = collection.first().select(band).projection()
    image = collection.mosaic().select(band)
    image = image.setDefaultProjection(native_proj)

    if resample != 'nearest':
        image = image.resample(resample)

    data_array = _download_processed_image(image, task_info, band)

    return DataLayer(
        name=dataset_name,
        data=[data_array],
        timestamps=[task_info.t_start],
        source=f"Google Earth Engine: {label}",
    )


# USGS 3DEP DEMs, finest first. The 1 m lidar DEM has gaps (none of Alaska's
# fires, patches elsewhere); the 10 m DEM covers the US seamlessly and fills them.
DEM_SOURCES: tuple[tuple[str, int], ...] = (
    ("USGS/3DEP/1m", 1),
    ("USGS/3DEP/10m_collection", 10),
)


def _dem_image(task_info: ProcessingTask) -> tuple[ee.Image, dict]:
    """3DEP elevation over the task ROI: 1 m where it exists, else 10 m.

    Each source is resampled bilinearly from its own grid, then mosaicked with
    the finest on top; the mosaic's default projection is the finest source's,
    so derived terrain (hillshade) is computed on that grid.

    Returns:
        ``(image, info)``: the single-band ``elevation`` image, and
        ``info`` with ``sources`` (used, finest first), ``coverage`` (fraction
        of the ROI each source has data for) and ``native_resolution`` (m, of
        the finest source used).

    Raises:
        ValueError: If no 3DEP DEM covers the ROI.
    """
    _ensure_ee_initialized()
    roi = ee.Geometry.Rectangle(task_info.bounds, task_info.crs, False)
    collections = [ee.ImageCollection(path).filterBounds(roi) for path, _ in DEM_SOURCES]
    sizes = ee.List([c.size() for c in collections]).getInfo()
    used = [(path, res, c) for (path, res), c, n in zip(DEM_SOURCES, collections, sizes) if n]
    if not used:
        raise ValueError(
            f"No USGS 3DEP DEM ({', '.join(p for p, _ in DEM_SOURCES)}) covers "
            f"the ROI. Bounds: {task_info.bounds}")

    images = []
    for _, _, collection in used:
        native_proj = collection.first().select('elevation').projection()
        images.append(collection.mosaic().select('elevation')
                      .setDefaultProjection(native_proj).resample('bilinear'))

    masks = ee.Image.cat([img.mask().gt(0).rename(f"s{i}") for i, img in enumerate(images)])
    fractions = masks.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=roi, scale=max(task_info.resolution, 30),
        maxPixels=int(1e10), bestEffort=True).getInfo() or {}
    coverage = {path: round(float(fractions.get(f"s{i}") or 0.0), 4)
                for i, (path, _, _) in enumerate(used)}

    # Drop candidate collections whose tile footprints intersect the ROI box
    # without contributing any valid pixels (otherwise 1 m metadata and default
    # projection would be stamped onto a purely 10 m DEM).
    active = [
        (path, res, col, img)
        for (path, res, col), img in zip(used, images)
        if coverage.get(path, 0.0) > 0.0
    ]
    if not active:
        raise ValueError(
            f"No USGS 3DEP DEM has valid elevation pixels in the ROI "
            f"(coverage={coverage}). Bounds: {task_info.bounds}"
        )

    finest_proj = active[0][2].first().select('elevation').projection()
    active_images = [img for _, _, _, img in active]
    # ImageCollection.mosaic() puts the last image on top: coarsest first.
    dem = ee.ImageCollection(active_images[::-1]).mosaic().rename('elevation') \
        .setDefaultProjection(finest_proj)

    if len(active) > 1 or active[0][0] != DEM_SOURCES[0][0]:
        log.info(f"3DEP coverage of {task_info.event_id}: {coverage}")
    return dem, {
        'sources': [path for path, _, _, _ in active],
        'coverage': coverage,
        'native_resolution': active[0][1],
    }


def _dem_source_label(info: dict) -> str:
    """Human-readable DEM provenance for a layer's ``source``."""
    first, *rest = info['sources']
    return first + (f" (gaps filled from {', '.join(rest)})" if rest else "")


def download_usgs(task_info: ProcessingTask) -> DataLayer:
    """Download USGS 3DEP elevation: 1 m lidar, gaps filled from 3DEP 10 m.

    Args:
        task_info: Task configuration with bounds and resolution.

    Returns:
        DataLayer containing elevation in meters (int16). ``note`` records the
        DEMs used and the fraction of the ROI each covers (:func:`_dem_image`).
    """
    log.info(f"Downloading USGS data for event_id: {task_info.event_id}")
    dem, info = _dem_image(task_info)
    data_array = _download_processed_image(dem, task_info, 'elevation')
    return DataLayer(
        name="elevation",
        data=[np.around(data_array).astype(np.int16)],
        timestamps=[task_info.t_start],
        source=f"Google Earth Engine: {_dem_source_label(info)}",
        native_resolution=info['native_resolution'],
        unit="m",
        note={'dem_sources': info['sources'], 'dem_coverage': info['coverage']},
    )


def _format_lat_lon_string(val: int, is_lon: bool) -> str:
    """Format lat/lon integers for GBA tile filenames.
    
    Args:
        val: Latitude or longitude value.
        is_lon: True for longitude, False for latitude.
    
    Returns:
        Formatted string (e.g., -120 -> 'w120', 35 -> 'n35').
    """
    if is_lon:
        prefix = 'e' if val >= 0 else 'w'
        return f"{prefix}{abs(val):03d}"
    else:
        prefix = 'n' if val >= 0 else 's'
        return f"{prefix}{abs(val):02d}"


def _get_gba_tile_ids(bounds: tuple[float, float, float, float]) -> list[str]:
    """Calculate Global Building Atlas tile IDs needed to cover the bounds.
    
    The GBA uses 5x5 degree tiles with naming format: w120_n35_w115_n30
    representing {WestLon}_{NorthLat}_{EastLon}_{SouthLat}.
    
    Args:
        bounds: Bounding box as (minx, miny, maxx, maxy) in EPSG:4326;
            ``minx > maxx`` means that it crosses the antimeridian.
    
    Returns:
        List of full GEE asset paths for the required tiles.
    """
    min_x, min_y, max_x, max_y = bounds
    if min_x > max_x:
        return (_get_gba_tile_ids((min_x, min_y, 180.0, max_y))
                + _get_gba_tile_ids((-180.0, min_y, max_x, max_y)))

    start_x = math.floor(min_x / 5.0) * 5
    start_y = math.floor(min_y / 5.0) * 5

    tile_paths = []
    base_path = "projects/sat-io/open-datasets/GLOBAL_BUILDING_ATLAS"

    curr_x = start_x
    while curr_x < max_x:
        curr_y = start_y
        while curr_y < max_y:
            tile_w = int(curr_x)
            tile_s = int(curr_y)
            tile_e = int(curr_x + 5)
            tile_n = int(curr_y + 5)

            part1 = _format_lat_lon_string(tile_w, is_lon=True)
            part2 = _format_lat_lon_string(tile_n, is_lon=False)
            part3 = _format_lat_lon_string(tile_e, is_lon=True)
            part4 = _format_lat_lon_string(tile_s, is_lon=False)

            tile_id = f"{part1}_{part2}_{part3}_{part4}"
            tile_paths.append(f"{base_path}/{tile_id}")

            curr_y += 5
        curr_x += 5

    return tile_paths


def download_building_height(task_info: ProcessingTask) -> DataLayer:
    """Download building heights from the Global Building Atlas.
    
    Uses area-weighted averaging when multiple buildings fall within a single
    pixel, where larger footprint buildings contribute more to the average.
    
    Args:
        task_info: Task configuration with bounds and resolution.
    
    Returns:
        DataLayer containing building heights in meters.
    
    Raises:
        ValueError: If no tiles could be loaded for the region.
    """
    dataset_name = "building_height"
    log.info(
        f"Downloading {dataset_name} data for event_id: {task_info.event_id}"
    )
    _ensure_ee_initialized()

    roi = ee.Geometry.Rectangle(task_info.bounds, task_info.crs, False)

    transformer = Transformer.from_crs(
        task_info.crs, "EPSG:4326", always_xy=True)
    latlon_bounds = transformer.transform_bounds(*task_info.bounds, densify_pts=21)

    tile_paths = _get_gba_tile_ids(latlon_bounds)
    log.info(f"Identified GBA tiles: {tile_paths}")

    # Load and merge tile collections; verify asset existence when possible so
    # an absent ocean/remote tile does not fail the whole layer at getInfo time.
    collection = None
    loaded_tiles: list[str] = []
    missing_tiles: list[str] = []
    get_asset = getattr(getattr(ee, "data", None), "getAsset", None)
    for path in tile_paths:
        if callable(get_asset):
            try:
                get_asset(path)
            except Exception as e:
                msg = str(e).lower()
                if "not found" in msg or "does not exist" in msg:
                    log.warning(f"GBA tile asset absent: {path}")
                    missing_tiles.append(path)
                    continue
                raise
        try:
            col = ee.FeatureCollection(path)
            if collection is None:
                collection = col
            else:
                collection = collection.merge(col)
            loaded_tiles.append(path)
        except Exception as e:
            log.warning(
                f"Could not load GBA tile: {path}. Error: {e}"
            )
            missing_tiles.append(path)

    if collection is None:
        raise ValueError(
            "Could not load any building atlas tiles for the requested region."
        )

    # Filter to ROI and valid buildings. The Global Building Atlas has a dense
    # noise floor of spurious low-height footprints; heights at or below ~3.97 m
    # are dominated by this reconstruction artifact rather than real low buildings,
    # so dropping them (and null heights) removes a uniform background bias without
    # losing genuine structures.
    height_threshold_m = 3.971
    clipped = collection.filterBounds(roi)
    clipped = clipped.filter(
        ee.Filter.And(
            ee.Filter.neq('height', None),
            ee.Filter.gt('height', height_threshold_m)
        )
    )

    count = clipped.size().getInfo()
    log.info(f"Buildings in region: {count}")

    note = {
        'aggregation': 'area-weighted average',
        'n_buildings': int(count),
        'height_threshold_m': height_threshold_m,
        'tiles': loaded_tiles,
        'missing_tiles': missing_tiles if missing_tiles else None,
    }
    if count == 0:
        # Short-circuit empty collections so we never invoke reduceToImage on 0
        # features (common in wilderness / Alaska fires).
        return DataLayer(
            name=dataset_name,
            data=[np.zeros(task_info.shape, dtype=np.float32)],
            timestamps=[task_info.t_start],
            source=f"Global Building Atlas (Tiles: {len(loaded_tiles)})",
            native_resolution=3,
            unit="m",
            note=note,
        )

    def add_weighted_height(feature):
        """Add height*area and area properties for weighted averaging."""
        height = ee.Number(feature.get('height'))
        area = feature.geometry().area()
        return feature.set(
            'height_x_area', height.multiply(area)
        ).set('footprint_area', area)

    clipped = clipped.map(add_weighted_height)

    height_x_area_raster = clipped.reduceToImage(
        properties=["height_x_area"],
        reducer=ee.Reducer.sum()
    )

    area_raster = clipped.reduceToImage(
        properties=["footprint_area"],
        reducer=ee.Reducer.sum()
    )

    height_raster = height_x_area_raster.divide(
        area_raster
    ).unmask(0).rename(dataset_name)

    data_array = _download_processed_image(
        height_raster, task_info, band_name=dataset_name
    )

    return DataLayer(
        name=dataset_name,
        data=[data_array],
        timestamps=[task_info.t_start],
        source=f"Global Building Atlas (Tiles: {len(loaded_tiles)})",
        native_resolution=3,
        unit="m",
        note=note,
    )


def download_eca(task_info: ProcessingTask) -> DataLayer:
    """Download ESA WorldCover land cover classification.
    
    Args:
        task_info: Task configuration with bounds and resolution.
    
    Returns:
        DataLayer containing land cover classes (int16).
    """
    log.info(f"Downloading ESA WorldCover data for event_id: {task_info.event_id}")
    data = download_gee_task(
        task_info,
        dataset_name="landcover",
        band="Map",
        imagecollection="ESA/WorldCover/v200",
        resample='nearest',
    )
    return replace(
        data,
        data=[np.around(data.data[0]).astype(np.int16)],
        native_resolution=10,
        unit="class",
        categories={
            0: "No Data",
            10: "Tree cover",
            20: "Shrubland",
            30: "Grassland",
            40: "Cropland",
            50: "Built-up",
            60: "Bare / sparse vegetation",
            70: "Snow and ice",
            80: "Permanent water bodies",
            90: "Herbaceous wetland",
            95: "Mangroves",
            100: "Moss and lichen",
        },
    )


def download_tc(task_info: ProcessingTask) -> DataLayer:
    """Download the 2020 Sentinel-2 LAI snapshot (``lai_tc``), kept for comparison.

    Args:
        task_info: Task configuration with bounds and resolution.

    Returns:
        DataLayer ``lai_tc`` with LAI values in m²/m².
    """
    log.info(f"Downloading TC LAI (2020) for event_id: {task_info.event_id}")

    ASSET_ROOT = 'projects/tc-global-urban/assets/'
    FILENAMES = [
        'LAI_Grid_30deg_101_2020-07-02', 'LAI_Grid_30deg_102_2020-07-02', 'LAI_Grid_30deg_103_2020-07-02',
        'LAI_Grid_30deg_104_2020-07-02', 'LAI_Grid_30deg_105_2020-07-02', 'LAI_Grid_30deg_107_2020-07-02',
        'LAI_Grid_30deg_108_2020-07-02', 'LAI_Grid_30deg_0_2020-07-02',   'LAI_Grid_30deg_1_2020-07-02',
        'LAI_Grid_30deg_2_2020-07-02',   'LAI_Grid_30deg_3_2020-07-02',   'LAI_Grid_30deg_4_2020-07-02',
        'LAI_Grid_30deg_5_2020-07-02',   'LAI_Grid_30deg_6_2020-07-02',   'LAI_Grid_30deg_7_2020-07-02',
        'LAI_Grid_30deg_8_2020-07-02',   'LAI_Grid_30deg_9_2020-07-02',   'LAI_Grid_30deg_10_2020-07-02',
        'LAI_Grid_30deg_11NE_2020-07-02', 'LAI_Grid_30deg_11NW_2020-07-02', 'LAI_Grid_30deg_11SE_2020-07-02',
        'LAI_Grid_30deg_11SW_2020-07-02', 'LAI_Grid_30deg_12_2020-07-02',  'LAI_Grid_30deg_13_2020-07-02',
        'LAI_Grid_30deg_14_2020-07-02',  'LAI_Grid_30deg_15_2020-07-02',  'LAI_Grid_30deg_16NE_2020-07-02',
        'LAI_Grid_30deg_16NW_2020-07-02', 'LAI_Grid_30deg_16SE_2020-07-02', 'LAI_Grid_30deg_16SW_2020-07-02',
        'LAI_Grid_30deg_17_2020-07-02',  'LAI_Grid_30deg_18_2020-07-02',  'LAI_Grid_30deg_19_2020-07-02',
        'LAI_Grid_30deg_20_2020-07-02',  'LAI_Grid_30deg_21NE_2020-07-02', 'LAI_Grid_30deg_21NW_2020-07-02',
        'LAI_Grid_30deg_21SE_2020-07-02', 'LAI_Grid_30deg_21SW_2020-07-02', 'LAI_Grid_30deg_22_2020-07-02',
        'LAI_Grid_30deg_23_2020-07-02',  'LAI_Grid_30deg_24_2020-07-02',  'LAI_Grid_30deg_25_2020-07-02',
        'LAI_Grid_30deg_26_2020-07-02',  'LAI_Grid_30deg_27_2020-07-02',  'LAI_Grid_30deg_28_2020-07-02',
        'LAI_Grid_30deg_29_2020-07-02',  'LAI_Grid_30deg_30_2020-07-02',  'LAI_Grid_30deg_31_2020-07-02',
        'LAI_Grid_30deg_32_2020-07-02',  'LAI_Grid_30deg_33_2020-07-02',  'LAI_Grid_30deg_34_2020-07-02',
        'LAI_Grid_30deg_35_2020-07-02',  'LAI_Grid_30deg_36_2020-07-02',  'LAI_Grid_30deg_37_2020-07-02',
        'LAI_Grid_30deg_38_2020-07-02',  'LAI_Grid_30deg_39_2020-07-02',  'LAI_Grid_30deg_40_2020-07-02',
        'LAI_Grid_30deg_41_2020-07-02',  'LAI_Grid_30deg_42_2020-07-02',  'LAI_Grid_30deg_43_2020-07-02',
        'LAI_Grid_30deg_44_2020-07-02',  'LAI_Grid_30deg_45_2020-07-02',  'LAI_Grid_30deg_46_2020-07-02',
        'LAI_Grid_30deg_47_2020-07-02',  'LAI_Grid_30deg_48_2020-07-02',  'LAI_Grid_30deg_49_2020-07-02',
        'LAI_Grid_30deg_50_2020-07-02',  'LAI_Grid_30deg_51_2020-07-02',  'LAI_Grid_30deg_52_2020-07-02',
        'LAI_Grid_30deg_53_2020-07-02',  'LAI_Grid_30deg_54_2020-07-02',  'LAI_Grid_30deg_55_2020-07-02',
        'LAI_Grid_30deg_56_2020-07-02',
    ]

    def prepare_lai_image(filename: str) -> ee.Image:
        """Load LAI image and normalize band name."""
        return ee.Image(ASSET_ROOT + filename).select([0]).rename('lai')

    image_list = [prepare_lai_image(name) for name in FILENAMES]

    data = download_gee_task(
        task_info=task_info,
        dataset_name="lai_tc",
        imagecollection=image_list,
        band="lai",
        resample='bilinear',
        source_label=f"{ASSET_ROOT}LAI_Grid_30deg_*_2020-07-02",
    )

    # The source asset stores LAI scaled by 10 (integer 0-~80); divide to recover
    # physical LAI in m2/m2 (typically 0-8).
    return replace(
        data,
        data=[data_array.astype(np.float32) / 10.0 for data_array in data.data],
        native_resolution=10,
        unit="m2/m2",
        note={"snapshot": "2020-07-02"},
    )


# --- Pre-fire LAI: HLS v2.0 + SL2P --------------------------------------------

LAI_TILE_PX = 256           # computePixels tile edge; split in four on compute limits
LAI_MIN_TILE_PX = 32
LAI_TILE_WORKERS = 8
LAI_TILE_ATTEMPTS = 4
LAI_TILE_TOO_BIG = ("memory limit", "computation timed out", "too many pixels")
_LAI_NODATA = -9999.0
_HLS_PX = 30                # HLS native pixel size (m)
_LAI_SOURCE = ("NASA HLS v2.0 (HLSL30 + HLSS30) via Google Earth Engine; "
               "LEAF-Toolbox SL2P Landsat-8 network (NNT1)")


def _utc_ms(dt: datetime) -> int:
    """Epoch milliseconds of a naive-UTC datetime."""
    return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)


def _utm_crs(task_info: ProcessingTask) -> str:
    """WGS 84 UTM zone at the grid center: the 30 m working grid of the HLS composites."""
    minx, miny, maxx, maxy = task_info.bounds
    lon, lat = Transformer.from_crs(task_info.crs, "EPSG:4326", always_xy=True).transform(
        (minx + maxx) / 2, (miny + maxy) / 2)
    zone = int((lon + 180) // 6) % 60 + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def _hls_scenes(roi, start: datetime, end: datetime) -> list[dict]:
    """HLS L30 + S30 granules over ``roi`` acquired in ``[start, end)``, oldest first."""
    rows = []
    for coll in (sl2p.HLS_L30, sl2p.HLS_S30):
        sensor = "L30" if coll == sl2p.HLS_L30 else "S30"
        features = (ee.ImageCollection(coll).filterBounds(roi)
                    .filterDate(_utc_ms(start), _utc_ms(end))
                    .map(lambda img: ee.Feature(None, {
                        "id": img.get("system:index"), "t": img.get("system:time_start"),
                        "nbar_sza": img.get("NBAR_SOLAR_ZENITH"),
                        "mean_sza": img.get("MEAN_SUN_ZENITH_ANGLE"),
                        "product": img.get("LANDSAT_PRODUCT_ID" if sensor == "L30"
                                           else "PRODUCT_URI")}))
                    .getInfo()["features"])
        for feature in features:
            p = feature["properties"]
            t = datetime.fromtimestamp(p["t"] / 1000, tz=timezone.utc).replace(tzinfo=None)
            sza = p.get("nbar_sza")
            fallback = sza is None
            if fallback:
                sza = p.get("mean_sza")
            cos, clamped = sl2p.cos_sza(sza) if sza is not None else (None, False)
            rows.append({
                "coll": coll, "sensor": sensor, "id": p["id"], "t": t, "date": t.date().isoformat(),
                # LC08 / LC09, S2A / S2B: one observation per platform and UTC date.
                "platform": (p.get("product") or "")[:4 if sensor == "L30" else 3] or sensor,
                "sza": sza, "sza_fallback": fallback, "cos_sza": cos, "cos_sza_clamped": clamped,
            })
    rows.sort(key=lambda r: (r["t"], r["id"]))
    return rows


def _hls_observations(scenes: list[dict]) -> list[tuple[str, Any]]:
    """One image per (platform, UTC date), averaging same-pass granules of adjacent tiles.

    Groups come from the client-side scene table, while every granule runs through
    one shared server-side function (``ImageCollection.map``), so the request graph
    stays small even for hundreds of granules.
    """
    groups: dict[tuple[str, str], list[dict]] = {}
    for s in scenes:
        groups.setdefault((s["date"], s["platform"]), []).append(s)
    obs = []
    for (day, _), members in sorted(groups.items()):
        granules = ee.ImageCollection([
            ee.Image(f"{m['coll']}/{m['id']}")
            .select([*sl2p.HLS_BANDS[m["coll"]], "Fmask"], [*sl2p.REFL, "Fmask"])
            .set("cos_sza", m["cos_sza"])
            for m in members
        ]).map(sl2p.prep_hls)
        obs.append((day, granules.select(list(sl2p.OBS_VALUES)).mean()
                    .addBands(granules.select(list(sl2p.OBS_FLAGS)).max()).toFloat()))
    return obs


def _empty_obs():
    """Masked values and zero counts, so a window without scenes keeps its bands."""
    values = ee.Image.constant([0.0] * len(sl2p.OBS_VALUES)).rename(list(sl2p.OBS_VALUES))
    flags = ee.Image.constant([0.0] * len(sl2p.OBS_FLAGS)).rename(list(sl2p.OBS_FLAGS))
    return values.updateMask(0).addBands(flags).toFloat()


def _window(obs: list[tuple[str, Any]], start: datetime, end: datetime):
    """Observations with UTC date in ``[start, end)`` (both at 00:00 UTC)."""
    lo, hi = start.date().isoformat(), end.date().isoformat()
    return ee.ImageCollection([img for day, img in obs if lo <= day < hi] + [_empty_obs()])


def _prefire_image(obs, cutoff: datetime):
    """Per-pixel median SL2P LAI per window, plus 0/1 water and clear-land counts (90 d)."""
    bands = [_window(obs, cutoff - timedelta(days=n), cutoff).select("lai").median()
             .rename(f"lai_{n}d") for n in LAI_WINDOWS_DAYS]
    longest = _window(obs, cutoff - timedelta(days=max(LAI_WINDOWS_DAYS)), cutoff)
    counts = longest.select(["water", "clear"]).sum().rename(["n_water", "n_clear"])
    return ee.Image.cat(bands + [counts]).toFloat()


def _peak_image(obs, cutoff: datetime):
    """Largest SL2P LAI of the reflectance medians of consecutive pre-fire windows."""
    windows = []
    for k in range(LAI_PEAK_N_WINDOWS):
        end = cutoff - timedelta(days=LAI_PEAK_WINDOW_DAYS * k)
        col = _window(obs, end - timedelta(days=LAI_PEAK_WINDOW_DAYS), end)
        enough = col.select("valid").sum().gte(LAI_PEAK_MIN_OBS)
        median = col.select([*sl2p.REFL, "cosSZA"]).median().updateMask(enough)
        lai = sl2p.lai_ee(sl2p.network_inputs_ee(median, median.select("cosSZA")))
        windows.append(lai.updateMask(sl2p.domain_ok_ee(median)).rename("lai"))
    peak = ee.ImageCollection(windows).max().rename("lai_peak")
    n_windows = ee.Image.cat([w.mask().gt(0).unmask(0) for w in windows]) \
        .reduce(ee.Reducer.sum()).rename("n_windows")
    return peak.addBands(n_windows).toFloat()


def _to_task_grid(image, task_info: ProcessingTask, working_crs: str):
    """Mean of the valid 30 m pixels in each task-grid cell."""
    minx, _, _, maxy = task_info.bounds
    res = task_info.resolution
    return (image.setDefaultProjection(crs=working_crs,
                                       crsTransform=[_HLS_PX, 0, 0, 0, -_HLS_PX, 0])
            .reduceResolution(reducer=ee.Reducer.mean(),
                              maxPixels=max(64, math.ceil(res / _HLS_PX + 2) ** 2))
            .reproject(crs=task_info.crs, crsTransform=[res, 0, minx, 0, -res, maxy]))


def _download_tiles(image, task_info: ProcessingTask, tile: int = LAI_TILE_PX,
                    workers: int = LAI_TILE_WORKERS) -> tuple[dict[str, np.ndarray], dict]:
    """Fetch every band of ``image`` on the task grid in 2-D ``computePixels`` tiles.

    A tile that hits an Earth Engine compute limit is split in four (down to
    ``LAI_MIN_TILE_PX``); other errors are retried with backoff. Masked pixels
    come back as NaN. Returns the bands by name and download statistics.
    """
    import threading

    height, width = task_info.shape
    minx, _, _, maxy = task_info.bounds
    res = task_info.resolution
    names = image.bandNames().getInfo()
    expression = image.unmask(_LAI_NODATA).toFloat()
    out = np.full((len(names), height, width), np.nan, dtype=np.float32)
    stats = {"tile_px": tile, "tiles": 0, "splits": 0, "retries": 0,
             "graph_bytes": len(ee.serializer.toJSON(expression))}
    lock = threading.Lock()

    def count(key: str) -> None:
        with lock:
            stats[key] += 1

    def fetch(r0: int, c0: int, h: int, w: int) -> None:
        request = {
            "expression": expression, "fileFormat": "NUMPY_NDARRAY", "bandIds": names,
            "grid": {"dimensions": {"width": w, "height": h},
                     "affineTransform": {"scaleX": res, "shearX": 0, "translateX": minx + c0 * res,
                                         "shearY": 0, "scaleY": -res, "translateY": maxy - r0 * res},
                     "crsCode": task_info.crs},
        }
        for attempt in range(LAI_TILE_ATTEMPTS):
            try:
                block = ee.data.computePixels(request)
            except Exception as exc:
                too_big = any(k in str(exc).lower() for k in LAI_TILE_TOO_BIG)
                if too_big and max(h, w) > LAI_MIN_TILE_PX:
                    count("splits")
                    h2, w2 = (h + 1) // 2, (w + 1) // 2
                    for rr, cc, hh, ww in ((r0, c0, h2, w2), (r0, c0 + w2, h2, w - w2),
                                           (r0 + h2, c0, h - h2, w2),
                                           (r0 + h2, c0 + w2, h - h2, w - w2)):
                        if hh > 0 and ww > 0:
                            fetch(rr, cc, hh, ww)
                    return
                if attempt + 1 == LAI_TILE_ATTEMPTS:
                    raise
                count("retries")
                log.info(f"Tile ({r0}, {c0}, {h}x{w}) failed ({exc}); retrying")
                time.sleep(2 ** (attempt + 1))
                continue
            for i, name in enumerate(names):
                arr = block[name]
                if arr.shape != (h, w):
                    raise ValueError(
                        f"Tile ({r0}, {c0}) band {name} has shape {arr.shape}, expected {(h, w)}")
                out[i, r0:r0 + h, c0:c0 + w] = arr
            count("tiles")
            return

    t0 = time.monotonic()
    jobs = [(r, c, min(tile, height - r), min(tile, width - c))
            for r in range(0, height, tile) for c in range(0, width, tile)]
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
        for future in [pool.submit(fetch, *job) for job in jobs]:
            future.result()
    stats["seconds"] = round(time.monotonic() - t0, 1)
    out[out == _LAI_NODATA] = np.nan
    return dict(zip(names, out)), stats


def _source_stats(lai: np.ndarray, source: np.ndarray) -> dict:
    """Window shares and zero semantics of ``lai_prefire``, all derived from ``source``."""
    counts = np.bincount(source.ravel(), minlength=len(LAI_SOURCE_LEGEND))
    land = source != 4
    land_valid = int(np.isin(source, (1, 2, 3)).sum())
    return {
        # land = every cell but HLS water; *_all uses the full grid.
        "missing_fraction_30d": float(np.mean(source[land] != 1)) if land.any() else 1.0,
        "missing_fraction_30d_all": float(np.mean(source != 1)),
        "source_fractions": {f"{k}_{v}": float(counts[k] / source.size)
                             for k, v in LAI_SOURCE_LEGEND.items()},
        "source_legend": {str(k): v for k, v in LAI_SOURCE_LEGEND.items()},
        "land_coverage": float(land_valid / land.sum()) if land.any() else 0.0,
        "valid_zero_fraction": float(np.mean((lai == 0) & (source != 0))),
        "nodata_zero_fraction": float(counts[0] / source.size),
        "n_land_valid": land_valid,
    }


def _compose_prefire(bands: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Cascade the window medians per task-grid cell and assign the source codes.

    A cell takes its 30 d value, else 60 d, else 90 d (source 1/2/3). Cells where
    clear Fmask water outnumbers clear land observations over the longest window
    are water (source 4, LAI 0). Cells without any value are nodata (source 0, LAI 0).
    """
    windows = [bands[f"lai_{n}d"] for n in LAI_WINDOWS_DAYS]
    has = [np.isfinite(w) for w in windows]
    n_water = np.nan_to_num(bands["n_water"])
    n_clear = np.nan_to_num(bands["n_clear"])
    water = (n_water > n_clear) & (n_water > 0)
    source = np.select(has, list(range(1, len(windows) + 1)), 0).astype(np.uint8)
    lai = np.select(has, windows, 0.0)
    source[water] = 4
    lai[water] = 0.0
    lai = np.clip(lai, *sl2p.LAI_RANGE).astype(np.float32)
    return lai, source, _source_stats(lai, source)


def _compose_peak(bands: dict[str, np.ndarray], water: np.ndarray) -> tuple[np.ndarray, dict]:
    """``lai_peak`` with nodata and HLS water set to 0."""
    peak = bands["lai_peak"]
    missing = ~np.isfinite(peak)
    lai = np.clip(np.where(missing | water, 0.0, peak), *sl2p.LAI_RANGE).astype(np.float32)
    land = ~water
    windows = bands["n_windows"][land]
    return lai, {
        "missing_fraction": float(np.mean(missing[land])) if land.any() else 1.0,
        "nodata_zero_fraction": float(np.mean(missing & land)),
        "water_fraction": float(np.mean(water)),
        "mean_valid_windows": float(np.nanmean(windows)) if np.isfinite(windows).any() else 0.0,
    }


def _scene_counts(scenes: list[dict], start: datetime, end: datetime) -> dict:
    sel = [s for s in scenes if start <= s["t"] < end]
    return {"L30": sum(s["sensor"] == "L30" for s in sel),
            "S30": sum(s["sensor"] == "S30" for s in sel),
            "platform_days": len({(s["date"], s["platform"]) for s in sel}),
            "start_utc": start.isoformat(), "end_utc_exclusive": end.isoformat(),
            "last_scene_utc": sel[-1]["t"].isoformat() if sel else None}


def download_lai(task_info: ProcessingTask) -> list[DataLayer]:
    """Build the LAI group: ``lai_tc``, ``lai_prefire``, ``lai_peak``, ``lai_prefire_source``.

    ``lai_prefire`` takes HLS v2.0 L30 + S30 granules from the 30 days before
    ignition, runs SL2P on each clear observation (one per platform and UTC date),
    takes the per-pixel median, then averages the valid 30 m pixels of each task-grid
    cell. Cells without a 30 d value take the 60 d, then the 90 d median; HLS water
    is a valid 0. ``lai_peak`` is the largest of six consecutive 60 d windows over
    the year before ignition (reflectance median of at least two clear observations,
    then one SL2P pass). Imagery ends at ignition-day 00:00 UTC (exclusive).

    Raises:
        LayerUnavailable: no HLS scene in the 90 d before ignition (HLS L30 starts
            2013-04, S30 2015-11), or no valid land cell in ``lai_prefire``.
    """
    log.info(f"Building pre-fire HLS SL2P LAI for event_id: {task_info.event_id}")
    _ensure_ee_initialized()
    cutoff = task_info.prefire_cutoff
    roi = ee.Geometry.Rectangle(task_info.bounds, task_info.crs, False)
    peak_days = LAI_PEAK_WINDOW_DAYS * LAI_PEAK_N_WINDOWS
    longest = max(LAI_WINDOWS_DAYS)

    scenes = _hls_scenes(roi, cutoff - timedelta(days=max(peak_days, longest)), cutoff)
    future = [s["id"] for s in scenes if s["t"] >= cutoff]
    if future:  # filterDate is exclusive at the cutoff; never let a future scene through
        raise RuntimeError(f"HLS granule(s) at or after the pre-fire cutoff {cutoff}: {future}")
    no_angle = [s["id"] for s in scenes if s["cos_sza"] is None]
    scenes = [s for s in scenes if s["cos_sza"] is not None]

    if not any(s["t"] >= cutoff - timedelta(days=longest) for s in scenes):
        raise LayerUnavailable(
            f"No HLS v2.0 scene in the {longest} d before {cutoff.date()} for "
            f"{task_info.event_id} (HLS L30 starts 2013-04, S30 2015-11)")

    obs = _hls_observations(scenes)
    working_crs = _utm_crs(task_info)
    bands, prefire_dl = _download_tiles(
        _to_task_grid(_prefire_image(obs, cutoff), task_info, working_crs), task_info)
    lai, source, stats = _compose_prefire(bands)
    if not stats.pop("n_land_valid"):
        raise LayerUnavailable(
            f"No valid HLS land observation in the {longest} d before {cutoff.date()} "
            f"for {task_info.event_id}")
    peak_bands, peak_dl = _download_tiles(
        _to_task_grid(_peak_image(obs, cutoff), task_info, working_crs), task_info)
    peak, peak_stats = _compose_peak(peak_bands, source == 4)
    tc = download_tc(task_info)

    prefire_scenes = [s for s in scenes if s["t"] >= cutoff - timedelta(days=longest)]
    common = {
        "algorithm": sl2p.ALGORITHM,
        "weights_source": dict(sl2p.LEAF_SOURCE),
        "domain_table": dict(sl2p.DOMAIN_SOURCE),
        "collections": [sl2p.HLS_L30, sl2p.HLS_S30],
        "angles": {"cosVZA": sl2p.COS_VZA, "cosRAA": sl2p.COS_RAA,
                   "cosSZA": "cos(NBAR_SOLAR_ZENITH), else MEAN_SUN_ZENITH_ANGLE; clamped",
                   "cos_sza_range": list(sl2p.COS_SZA_RANGE)},
        "fmask_excluded": "cloud, adjacent cloud/shadow, cloud shadow, snow/ice, water",
        "lai_type": "effective",
        "pre_fire": True,
        "cutoff_utc": cutoff.isoformat(),
        "n_future_scenes": 0,
        "last_scene_utc": scenes[-1]["t"].isoformat() if scenes else None,
        "sza_fallback_scenes": sum(s["sza_fallback"] for s in scenes),
        "scenes_without_sza": no_angle,
        "working_grid": f"{working_crs} {_HLS_PX} m",
        "aggregation": "mean of valid 30 m pixels per task-grid cell (reduceResolution)",
    }
    water_rule = (f"clear Fmask water outnumbers clear land observations in the "
                  f"{longest} d window (cell mean of 30 m counts)")
    windows = {f"{n}d": _scene_counts(scenes, cutoff - timedelta(days=n), cutoff)
               for n in LAI_WINDOWS_DAYS}
    prefire = DataLayer(
        name="lai_prefire", data=[lai], timestamps=[task_info.t_start], source=_LAI_SOURCE,
        native_resolution=_HLS_PX, unit="m2/m2",
        note={**common, **stats,
              "statistic": "per_pixel_median_sl2p",
              "windows_days": list(LAI_WINDOWS_DAYS),
              "cascade": "per task-grid cell: 30d, else 60d, else 90d",
              "n_scenes": windows,
              "cos_sza_clamped_scenes": sum(s["cos_sza_clamped"] for s in prefire_scenes),
              "water_rule": water_rule,
              "download": prefire_dl})
    source_layer = DataLayer(
        name="lai_prefire_source", data=[source], timestamps=[task_info.t_start],
        source=_LAI_SOURCE, native_resolution=_HLS_PX, unit="class",
        categories=dict(LAI_SOURCE_LEGEND),
        note={"source_legend": stats["source_legend"],
              "source_fractions": stats["source_fractions"],
              "missing_fraction_30d": stats["missing_fraction_30d"],
              "missing_fraction_30d_all": stats["missing_fraction_30d_all"],
              "windows_days": list(LAI_WINDOWS_DAYS), "water_rule": water_rule,
              "cutoff_utc": cutoff.isoformat(), "pre_fire": True})
    peak_windows = []
    for k in range(LAI_PEAK_N_WINDOWS):
        end = cutoff - timedelta(days=LAI_PEAK_WINDOW_DAYS * k)
        peak_windows.append(_scene_counts(scenes, end - timedelta(days=LAI_PEAK_WINDOW_DAYS), end))
    peak_layer = DataLayer(
        name="lai_peak", data=[peak], timestamps=[task_info.t_start], source=_LAI_SOURCE,
        native_resolution=_HLS_PX, unit="m2/m2",
        note={**common, **peak_stats,
              "statistic": "max over windows of sl2p(per_pixel_median_reflectance)",
              "window_days": LAI_PEAK_WINDOW_DAYS, "n_windows": LAI_PEAK_N_WINDOWS,
              "min_obs_per_window": LAI_PEAK_MIN_OBS,
              "n_scenes": peak_windows,
              "cos_sza_clamped_scenes": sum(s["cos_sza_clamped"] for s in scenes),
              "zero": "nodata and HLS water cells are 0",
              "download": peak_dl})
    log.info(f"[{task_info.event_id}] lai_prefire: missing_30d={stats['missing_fraction_30d']:.4%}, "
             f"sources={stats['source_fractions']}, {prefire_dl['seconds'] + peak_dl['seconds']:.0f} s")
    return [tc, prefire, peak_layer, source_layer]


# Sentinel-2 scene-classification (SCL) classes dropped per pixel: cloud shadow,
# medium/high-probability cloud, thin cirrus, snow/ice.
S2_MASKED_SCL = (3, 8, 9, 10, 11)


def download_sentinel2_rgb(task_info: ProcessingTask) -> DataLayer:
    """Download a pre-ignition Sentinel-2 L2A RGB median mosaic (180 d clear, fallback 365 d clear/all)."""
    log.info(f"Downloading pre-fire Sentinel-2 L2A mosaic for event_id: {task_info.event_id}")
    _ensure_ee_initialized()

    roi = ee.Geometry.Rectangle(task_info.bounds, task_info.crs, False)
    native_res = 10
    ignition = task_info.ignition
    # filterDate's end is exclusive: the ignition day itself is left out.
    end, start, fallback_start = (
        (ignition - timedelta(days=d)).strftime('%Y-%m-%d') for d in (0, 180, 365))

    year_before = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED") \
        .filterBounds(roi) \
        .filterDate(fallback_start, end) \
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
    n_year = year_before.size().getInfo()
    if n_year == 0:
        from firedataforge.errors import LayerUnavailable
        raise LayerUnavailable(
            f"No pre-fire Sentinel-2 imagery for {task_info.event_id} "
            f"({fallback_start} to {end}); US coverage starts in 2015-2016"
        )
    window = year_before.filterDate(start, end)
    n_window = window.size().getInfo()

    rgb_bands = ['B4', 'B3', 'B2']

    def keep_clear(img):
        scl = img.select('SCL')
        masked = ee.Image.cat([scl.eq(c) for c in S2_MASKED_SCL]).reduce(ee.Reducer.anyNonZero())
        return img.select(rgb_bands).updateMask(masked.Not())

    image = year_before.map(keep_clear).median().unmask(
        year_before.select(rgb_bands).median())
    if n_window:
        image = window.map(keep_clear).median().unmask(image)
    image = image.rename(['R', 'G', 'B'])
    # Scale Sentinel-2 values to 0-255 range (divide by 3000 for brighter visualization)
    image = image.divide(3000).multiply(255).clamp(0, 255)

    rgb_data = _download_rgb(image, task_info)

    rgb_array = np.stack(rgb_data, axis=-1).astype(np.uint8)

    log.info(f"✓ Downloaded sentinel2_rgb imagery: {rgb_array.shape}")

    return DataLayer(
        name="sentinel2_rgb",
        data=[rgb_array],
        timestamps=[task_info.t_start],
        source="Copernicus Sentinel-2 L2A Cloudless Mosaic (pre-fire)",
        native_resolution=native_res,
        unit="RGB (0-255)",
        note={
            'description': 'Pre-fire true color median composite; cloud, shadow and snow masked',
            'window': [start, end],
            'n_scenes': n_window,
            'fallback_window': [fallback_start, end],
            'n_scenes_fallback': n_year,
        },
    )


_TERRAIN_RGB_PALETTE: list[str] = [
    '3a8d52',  # low green
    '6cb27a',
    'a3c585',
    'e8e1a8',  # tan
    'c2a384',
    '8b6f4e',  # brown
    'd9d9d9',
    'ffffff',  # snow
]


def download_terrain_rgb(task_info: ProcessingTask) -> DataLayer:
    """Download a colored shaded-relief terrain visualization (Google-Maps style).

    Combines USGS 3DEP elevation (hypsometric color tint) with a hillshade
    (multiply blend) to produce an RGB image similar to the Google Maps
    "Terrain" view. Returns a uint8 array of shape (H, W, 3).

    Args:
        task_info: Task configuration with bounds and resolution.

    Returns:
        DataLayer containing an RGB array (H, W, 3) of uint8 values.
    """
    log.info(f"Downloading terrain RGB for event_id: {task_info.event_id}")
    _ensure_ee_initialized()

    roi = ee.Geometry.Rectangle(task_info.bounds, task_info.crs, False)

    elevation, dem_info = _dem_image(task_info)
    native_res = dem_info['native_resolution']

    # Compute local elevation stretch so the palette uses the full dynamic
    # range visible in the scene, not the global one.
    stats = elevation.reduceRegion(
        reducer=ee.Reducer.minMax(),
        geometry=roi,
        scale=max(task_info.resolution, 30),
        maxPixels=int(1e10),
        bestEffort=True,
    ).getInfo() or {}
    emin = stats.get('elevation_min')
    emax = stats.get('elevation_max')
    if emin is None or emax is None or emax <= emin:
        # Fall back to a sensible default range for very flat areas.
        emin = float(emin) if emin is not None else 0.0
        emax = emin + 1.0
    log.info(f"Terrain RGB elevation stretch: [{emin:.1f}, {emax:.1f}] m")

    # Hypsometric tint: visualize() produces a 3-band uint8 RGB image.
    tint = elevation.visualize(
        min=float(emin),
        max=float(emax),
        palette=_TERRAIN_RGB_PALETTE,
    )

    # Standard cartographic lighting (azimuth=315° NW, sun elevation=45°).
    hillshade = ee.Terrain.hillshade(elevation, azimuth=315, elevation=45)

    # Multiply blend: shaded = tint * (hillshade / 255). Done per-band so the
    # output stays a 3-band uint8 image.
    shade = hillshade.divide(255.0)
    shaded = tint.multiply(shade).clamp(0, 255).rename(['R', 'G', 'B'])
    shaded = shaded.resample('bilinear')

    rgb_data = _download_rgb(shaded, task_info)

    rgb_array = np.stack(rgb_data, axis=-1).clip(0, 255).astype(np.uint8)

    log.info(f"✓ Downloaded terrain RGB: {rgb_array.shape}")

    return DataLayer(
        name="terrain_rgb",
        data=[rgb_array],
        timestamps=[task_info.t_start],
        source=f"Computed from {_dem_source_label(dem_info)} via Google Earth Engine",
        native_resolution=native_res,
        unit="RGB (0-255)",
        note={
            'description': (
                'Colored shaded-relief (hypsometric tint × hillshade), '
                'Google-Maps terrain style'
            ),
            'dem_sources': dem_info['sources'],
            'dem_coverage': dem_info['coverage'],
            'elevation_stretch_m': [float(emin), float(emax)],
            'hillshade_azimuth_deg': 315,
            'hillshade_elevation_deg': 45,
            'palette': _TERRAIN_RGB_PALETTE,
        },
    )
