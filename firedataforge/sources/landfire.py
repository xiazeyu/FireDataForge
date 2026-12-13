"""LANDFIRE canopy fuels, from the newest version that predates the fire."""

import logging
import math
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from pyproj import Transformer
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from firedataforge.errors import LayerUnavailable
from firedataforge.events import ALASKA_CRS, DEFAULT_CRS, default_crs_for
from firedataforge.schemas import DataLayer, ProcessingTask

log = logging.getLogger(__name__)


LANDFIRE_SERVICE_URL = "https://lfps.usgs.gov/arcgis/rest/services"

# Versions whose CBD/CC layers the USGS image service carries. ``LF<year>``
# includes the disturbances (fires too) of <year>, so it shows post-fire fuels
# for any fire of <year> or earlier. LF2020 and LF2022 are archived on ScienceBase
# as whole-country zips (~2 GB per layer) with no windowed access, so 2021-2023
# fires use LF2016.
LANDFIRE_VERSIONS = (2016, 2023, 2024, 2025)

# LF2016 stops at the border; later versions map 90 km into Canada and Mexico.
# Grid cells LF2016 leaves unmapped are filled from this version.
LANDFIRE_FILL_VERSION = 2023

# output layer -> (LANDFIRE product, unit)
LANDFIRE_LAYERS = {
    "canopy_bulk_density": ("CBD", "100kg/m^3"),
    "canopy_cover": ("CC", "%"),
}

LANDFIRE_RES = 30
# Pixel edges sit at 15 m past the multiples of 30 m in both Albers grids.
LANDFIRE_GRID_OFFSET = 15


def select_landfire_version(ignition_year: int) -> tuple[int, bool]:
    """Newest LANDFIRE version from before a fire, and whether one exists.

    Fires up to 2016 predate every version served: they get the oldest one,
    flagged ``False`` because its fuels may already show the burn.
    """
    earlier = [v for v in LANDFIRE_VERSIONS if v < ignition_year]
    return (max(earlier), True) if earlier else (min(LANDFIRE_VERSIONS), False)


def _fetch_window(
    version: int, product: str, region: str, crs: str,
    bounds: tuple[float, float, float, float],
) -> tuple[np.ndarray, object]:
    """Native 30 m pixels covering ``bounds`` (in ``crs``), NaN where no data.

    Returns ``(array, affine transform)``.
    """
    def snap(value: float, rounding) -> int:
        cells = rounding((value - LANDFIRE_GRID_OFFSET) / LANDFIRE_RES)
        return cells * LANDFIRE_RES + LANDFIRE_GRID_OFFSET

    # Two extra pixels on each side for the bilinear kernel.
    pad = 2 * LANDFIRE_RES
    minx, miny = (snap(v, math.floor) - pad for v in bounds[:2])
    maxx, maxy = (snap(v, math.ceil) + pad for v in bounds[2:])
    width, height = (maxx - minx) // LANDFIRE_RES, (maxy - miny) // LANDFIRE_RES

    epsg = crs.split(":")[1]
    name = f"LF{version}_{product}_{region}"
    query = urllib.parse.urlencode({
        "bbox": f"{minx},{miny},{maxx},{maxy}", "bboxSR": epsg, "imageSR": epsg,
        "size": f"{width},{height}", "format": "tiff", "pixelType": "S16",
        "interpolation": "RSP_NearestNeighbor", "f": "image",
    })
    url = f"{LANDFIRE_SERVICE_URL}/Landfire_LF{version}/{name}/ImageServer/exportImage?{query}"
    try:
        with urllib.request.urlopen(url, timeout=180) as resp:
            payload = resp.read()
    except (urllib.error.URLError, TimeoutError) as e:
        raise RuntimeError(f"LANDFIRE request for {name} failed: {e}") from e
    # Service errors arrive as a JSON body with HTTP 200.
    if payload[:4] not in (b"II*\x00", b"MM\x00*"):
        raise RuntimeError(f"LANDFIRE service error for {name}: {payload[:200]!r}")

    with MemoryFile(payload) as mem, mem.open() as src:
        pixels = src.read(1)
    if pixels.shape != (height, width):
        raise RuntimeError(
            f"LANDFIRE {name} came back as {pixels.shape}, expected {(height, width)}")
    # Percent cover and 100 x kg/m^3 both stay below 100; fill values are
    # -9999 (unmapped) and 32767.
    valid = (pixels >= 0) & (pixels <= 100)
    return (np.where(valid, pixels, np.nan).astype(np.float32),
            from_origin(minx, maxy, LANDFIRE_RES, LANDFIRE_RES))


def _read_on_grid(
    task_info: ProcessingTask, version: int, product: str, region: str, crs: str,
) -> np.ndarray:
    """One LANDFIRE layer resampled bilinearly to the task grid (NaN = unmapped)."""
    native_bounds = Transformer.from_crs(task_info.crs, crs, always_xy=True) \
        .transform_bounds(*task_info.bounds, densify_pts=21)
    native, transform = _fetch_window(version, product, region, crs, native_bounds)
    grid = np.full(task_info.shape, np.nan, dtype=np.float32)
    reproject(
        native, grid,
        src_transform=transform, src_crs=crs, src_nodata=np.nan,
        dst_transform=from_origin(task_info.bounds[0], task_info.bounds[3],
                                  task_info.resolution, task_info.resolution),
        dst_crs=task_info.crs, dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return grid


def download_landfire(task_info: ProcessingTask) -> list[DataLayer]:
    """Download pre-fire canopy bulk density and canopy cover.

    The version is the newest one from before the ignition year
    (:func:`select_landfire_version`). Cells LF2016 does not map because they lie
    across the border are filled from :data:`LANDFIRE_FILL_VERSION`; cells no
    version maps (open ocean) are 0.

    Args:
        task_info: Task configuration with bounds and resolution.

    Returns:
        List of DataLayer (int16) for canopy bulk density and canopy cover.
        ``note`` records ``landfire_version``, ``pre_fire`` (whether all sources
        predate the fire), ``coverage`` (mapped fraction of the grid) and, when
        cells were filled, ``filled_from`` and ``filled_fraction``.

    Raises:
        LayerUnavailable: If LANDFIRE maps no cell of the grid.
    """
    version, pre_fire = select_landfire_version(task_info.ignition.year)
    log.info(f"Downloading LANDFIRE LF{version} data for event_id: {task_info.event_id}")
    if not pre_fire:
        log.warning(
            f"{task_info.event_id} burned in {task_info.ignition.year}, before every "
            f"LANDFIRE version served; LF{version} fuels may already show the burn")

    to_lonlat = Transformer.from_crs(task_info.crs, "EPSG:4326", always_xy=True)
    crs = default_crs_for(to_lonlat.transform_bounds(*task_info.bounds, densify_pts=21))
    region = {DEFAULT_CRS: "CONUS", ALASKA_CRS: "AK"}[crs]

    layers = []
    for layer_name, (product, unit) in LANDFIRE_LAYERS.items():
        grid = _read_on_grid(task_info, version, product, region, crs)
        note = {"landfire_version": f"LF{version}", "pre_fire": pre_fire}
        unmapped = np.isnan(grid)
        if version < LANDFIRE_FILL_VERSION and unmapped.any():
            fill = _read_on_grid(task_info, LANDFIRE_FILL_VERSION, product, region, crs)
            filled = unmapped & np.isfinite(fill)
            if filled.any():
                grid[filled] = fill[filled]
                note["filled_from"] = f"LF{LANDFIRE_FILL_VERSION}"
                note["filled_fraction"] = float(filled.mean())
                note["base_pre_fire"] = pre_fire
                note["pre_fire"] = pre_fire and LANDFIRE_FILL_VERSION < task_info.ignition.year
        mapped = np.isfinite(grid)
        if not mapped.any():
            raise LayerUnavailable(
                f"LANDFIRE {product} maps no cell of {task_info.event_id}'s grid")
        note["coverage"] = round(float(mapped.mean()), 4)
        layers.append(DataLayer(
            name=layer_name,
            data=[np.around(np.where(mapped, grid, 0)).astype(np.int16)],
            timestamps=[task_info.t_start],
            source=f"LANDFIRE LF{version} {product} {region} (USGS image service)",
            native_resolution=LANDFIRE_RES,
            unit=unit,
            note=note,
        ))
    return layers
