"""Filesystem paths and source-API constants for FireDataForge."""

import os
from typing import Optional


_PACKAGE_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ENV_PATH = os.path.join(_PACKAGE_PARENT, ".env")

# Capture process umask once (os.umask is process-global) to restore permissions on mkstemp files.
_ORIG_UMASK = os.umask(0)
os.umask(_ORIG_UMASK)
_DEFAULT_FILE_MODE = 0o666 & ~_ORIG_UMASK


def _apply_default_mode(path: str) -> None:
    """Restore standard umask-derived file permissions on a ``mkstemp`` file."""
    try:
        os.chmod(path, _DEFAULT_FILE_MODE)
    except OSError:
        pass


def _parse_env_file(path: str) -> dict[str, str]:
    """Parse a ``.env`` file into a dict of KEY -> value (last wins)."""
    data: dict[str, str] = {}
    if not os.path.exists(path):
        return data
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                data[key] = value
    return data


def _default_env_path(for_write: bool = False) -> str:
    """Resolve ``.env`` path: ``FIREDATAFORGE_ENV`` > repo root (checkout) > ``cwd/.env``."""
    del for_write  # symmetric read/write path
    explicit = os.environ.get("FIREDATAFORGE_ENV")
    if explicit:
        return explicit
    is_checkout = (
        os.path.exists(os.path.join(_PACKAGE_PARENT, "pyproject.toml"))
        or os.path.exists(os.path.join(_PACKAGE_PARENT, "main.py"))
    )
    if is_checkout:
        return _REPO_ENV_PATH
    return os.path.join(os.getcwd(), ".env")


def _load_env_early(path: Optional[str] = None) -> None:
    """Populate ``os.environ`` from ``.env`` before module constants freeze."""
    resolved = path if path is not None else _default_env_path(for_write=False)
    for key, value in _parse_env_file(resolved).items():
        os.environ.setdefault(key, value)


# Before the path/flag defaults below are frozen.
_load_env_early()


# On-disk buckets: DATASETS_DIR (user-managed archives) checked before CACHE_DIR (auto-managed).
DATASETS_DIR = os.environ.get("FIREDATAFORGE_DATASETS", "datasets")
CACHE_DIR = os.environ.get("FIREDATAFORGE_CACHE", "cache")

HERBIE_CACHE_NAME = "herbie"
FIRMS_CACHE_NAME = "FIRMS"
FEDS_CACHE_NAME = "FEDS25MTBS"
FIREPIX_CACHE_NAME = os.path.join(FEDS_CACHE_NAME, "firepix")
GLOBALWUI_CACHE_NAME = "GlobalWUI"
FIRELIST_CACHE_NAME = "mtbs_firelist.csv"

# Parent dir for unzipping examples.zip (contains datasets/FEDS25MTBS/ + events.txt).
EXAMPLES_UNZIP_ROOT = os.path.dirname(DATASETS_DIR) or "."

DEFAULT_FIRMS_DIR = os.path.join(DATASETS_DIR, "FIRMS")

# User-managed FEDS25MTBS archive and software-managed range-fetch cache.
FEDS_DIR = os.path.join(DATASETS_DIR, "FEDS25MTBS")
DEFAULT_FIREPIX_DIR = os.path.join(FEDS_DIR, "firepix")
FEDS_CACHE_DIR = os.path.join(CACHE_DIR, FEDS_CACHE_NAME)

# FEDS-MTBS archive on Zenodo (2012-2024, 7,739 fires; algorithm ref: Chen et al. 2022).
FEDS_MTBS_ZENODO_DOI = "10.5281/zenodo.20187962"
FEDS_MTBS_ZENODO_RECORD = "20187963"
FEDS_MTBS_ZENODO_URL = f"https://zenodo.org/records/{FEDS_MTBS_ZENODO_RECORD}"
FEDS_MTBS_CHEN_DOI = "10.1038/s41597-022-01343-0"
FEDS_MTBS_ZIP_NAME = "FEDS25MTBS.zip"
FEDS_MTBS_ZIP_URL = (
    f"https://zenodo.org/records/{FEDS_MTBS_ZENODO_RECORD}/files/{FEDS_MTBS_ZIP_NAME}"
)
FEDS_MTBS_YEARS = (2012, 2024)
# Separate ~280 MB fire-list GeoPackage (not inside FEDS25MTBS.zip).
FEDS_MTBS_FIRELIST_NAME = "fireslist_FEDS25MTBS_2012-2024.geojson"
FEDS_MTBS_FIRELIST_URL = (
    f"https://zenodo.org/records/{FEDS_MTBS_ZENODO_RECORD}/files/{FEDS_MTBS_FIRELIST_NAME}"
)
# Range-fetch missing FEDS fires by default; set FIREDATAFORGE_LAZY_FETCH=0 for offline runs.
LAZY_FETCH_DEFAULT = os.environ.get("FIREDATAFORGE_LAZY_FETCH", "1") not in ("0", "false", "False", "")

# Example/reproducibility bundle on Zenodo (fetched via --fetch-examples).
EXAMPLES_ZENODO_DOI = "10.5281/zenodo.20743743"
EXAMPLES_ZENODO_RECORD = os.environ.get(
    "FIREDATAFORGE_EXAMPLES_RECORD", "20743743"
)
EXAMPLES_ZENODO_URL = f"https://zenodo.org/records/{EXAMPLES_ZENODO_RECORD}"
EXAMPLES_ZIP_NAME = "examples.zip"

# Software-managed MTBS fire list cache (built via --build-firelist or live lookups).
DEFAULT_FIRELIST_CACHE = os.path.join(CACHE_DIR, FIRELIST_CACHE_NAME)

# Fallback window length (days) when neither FEDS perimeter nor end date is available.
DEFAULT_FIRE_WINDOW_DAYS = 15

# Pre-fire LAI group (``--only lai``): every member must be produced for the group to be ok.
LAI_LAYERS = ("lai_tc", "lai_prefire", "lai_peak", "lai_prefire_source")
LAI_WINDOWS_DAYS = (30, 60, 90)       # lai_prefire: 30 d, gaps filled from 60 d then 90 d
LAI_PEAK_WINDOW_DAYS = 60             # lai_peak: 6 consecutive 60 d windows (360 d)
LAI_PEAK_N_WINDOWS = 6
LAI_PEAK_MIN_OBS = 2                  # clear (platform, UTC date) observations per window
LAI_SOURCE_LEGEND = {0: "nodata", 1: "30d", 2: "60d", 3: "90d", 4: "water"}

# Files a newer release renamed, mapped to the group that supersedes them. They are never
# current and are removed once that group is rebuilt.
RETIRED_FILES = {"lai.npz": "lai"}  # v0.3.0 TC LAI, now lai_tc.npz

FIRMS_FILE_PATTERNS = ("fire_archive_SV-C2_*.csv", "fire_nrt_SV-C2_*.csv")
FIRMS_USECOLS = ['latitude', 'longitude', 'acq_date', 'acq_time', 'satellite', 'frp', 'confidence', 'daynight']

# NASA FIRMS Area API (requires FIRMS_MAP_KEY). Queries both S-NPP and NOAA-20 (SP + NRT).
FIRMS_API_BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
FIRMS_API_SOURCES = [
    "VIIRS_SNPP_SP", "VIIRS_SNPP_NRT",
    "VIIRS_NOAA20_SP", "VIIRS_NOAA20_NRT",
]
FIRMS_API_MAX_DAYS = 5  # max days per Area API request


__all__ = [
    'DATASETS_DIR', 'CACHE_DIR', 'EXAMPLES_UNZIP_ROOT',
    'HERBIE_CACHE_NAME', 'FIRMS_CACHE_NAME', 'FEDS_CACHE_NAME',
    'FIREPIX_CACHE_NAME', 'GLOBALWUI_CACHE_NAME', 'FIRELIST_CACHE_NAME',
    'DEFAULT_FIRMS_DIR',
    'FEDS_DIR', 'DEFAULT_FIREPIX_DIR', 'FEDS_CACHE_DIR',
    'DEFAULT_FIRELIST_CACHE', 'DEFAULT_FIRE_WINDOW_DAYS',
    'LAI_LAYERS', 'LAI_WINDOWS_DAYS', 'LAI_PEAK_WINDOW_DAYS', 'LAI_PEAK_N_WINDOWS',
    'LAI_PEAK_MIN_OBS', 'LAI_SOURCE_LEGEND', 'RETIRED_FILES',
    'FEDS_MTBS_ZENODO_DOI', 'FEDS_MTBS_ZENODO_RECORD', 'FEDS_MTBS_ZENODO_URL',
    'FEDS_MTBS_CHEN_DOI', 'FEDS_MTBS_ZIP_NAME', 'FEDS_MTBS_ZIP_URL', 'FEDS_MTBS_YEARS',
    'FEDS_MTBS_FIRELIST_NAME', 'FEDS_MTBS_FIRELIST_URL', 'LAZY_FETCH_DEFAULT',
    'EXAMPLES_ZENODO_DOI', 'EXAMPLES_ZENODO_RECORD', 'EXAMPLES_ZENODO_URL',
    'EXAMPLES_ZIP_NAME',
    'FIRMS_FILE_PATTERNS', 'FIRMS_USECOLS', 'FIRMS_API_BASE',
    'FIRMS_API_SOURCES', 'FIRMS_API_MAX_DAYS',
]
