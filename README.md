# FireDataForge

A framework for retrieving and harmonizing multi-source wildfire geospatial data into analysis-ready `.npz` stacks from a single MTBS Event ID.

- **Software DOI:** [10.5281/zenodo.20744739](https://doi.org/10.5281/zenodo.20744739)
- **Paper:** Xia, Z., Chen, L., Liu, Y., & Huang, H. (2026). *FireDataForge: A Unified Framework for Multi-Source Wildfire Data Retrieval and Integration*. In *2026 IEEE IRI*, pp. 528–531. [doi:10.1109/IRI69576.2026.00103](https://doi.org/10.1109/IRI69576.2026.00103) | Green OA: [arXiv:2606.21198](https://arxiv.org/abs/2606.21198) | Talk: [doi:10.5446/74076](https://doi.org/10.5446/74076)
- Please cite the paper if you use FireDataForge — see [Citation](#citation).

## Data Sources

| Dataset | Description | Native Resolution | Temporal Cadence | Feature Name(s) |
|---------|-------------|-------------------|------------------|-----------------|
| FEDS-MTBS | Object-tracked VIIRS fire perimeters and active firelines | 375 m | 12-hourly | `burn_perimeter`, `fireline` |
| VIIRS Active Fire | Fire Radiative Power (MW), split by day / night overpass | 375 m | ~2 overpasses/day | `frp_daytime`, `frp_nighttime` |
| FEDS × VIIRS *(derived)* | Per-segment max raw FRP from same-overpass hotspots | 375 m | 12-hourly | `fireline_max_frp` |
| 3DEP | Bare-earth elevation + shaded-relief RGB (1 m lidar; gaps & Alaska from 10 m) | 1 m / 10 m | Static | `elevation`, `terrain_rgb` |
| LANDFIRE | Pre-fire canopy bulk density & canopy cover ([details](#landfire-version)) | 30 m | Static (LF2016/2023/2024/2025) | `canopy_bulk_density`, `canopy_cover` |
| NIFC IFPH | Most-recent prior burn year per pixel (default 5-yr lookback; same-year fires only if contained before `t_start`) | Task grid (30 m) | ~Monthly | `recent_burn` |
| HRRR | 2 m relative humidity & 10 m wind components (CONUS HRRR / HRRR-Alaska) | 3 km | Hourly (AK: 3-hourly) | `r2`, `u10`, `v10` |
| Global Building Atlas | Per-building heights rasterized by area-weighted mean | 3 m | Static | `building_height` |
| ESA WorldCover | Land cover classification (11 classes, 2021) | 10 m | Static | `landcover` |
| HLS v2.0 + SL2P | Pre-fire effective LAI from Landsat-8/9 + Sentinel-2 ([details](#pre-fire-lai)) | 30 m | 30 / 60 / 90 d and 360 d before ignition | `lai_prefire`, `lai_prefire_source`, `lai_peak` |
| Global LAI | Sentinel-2 Leaf Area Index (2020 snapshot, for comparison) | 10 m | Static | `lai_tc` |
| Sentinel-2 Mosaic | Pre-fire cloud/snow-free RGB median (180 d before ignition, fallback 365 d) | 10 m | Pre-fire composite | `sentinel2_rgb` |
| Global WUI | Wildland–Urban Interface classes (ca. 2020) | 10 m | Static | `wui` |

## Installation

Requires Python 3.12+ (tested on 3.14).

**From PyPI** (installs the Python API and the `firedataforge` CLI):

```bash
pip install firedataforge
firedataforge <event_id>
```

**From source** (adds `plot.py`, `to_geotiff.py`, `examples/`, `benchmark/`, and `validation/`):

```bash
git clone https://github.com/xiazeyu/FireDataForge.git
cd FireDataForge
uv sync
source .venv/bin/activate   # or prefix commands with `uv run`
```

`firedataforge …` and `python main.py …` share the same CLI. Examples below use `python main.py`; swap in `firedataforge` for PyPI installs. By default, `datasets/`, `cache/`, and `output/` are created under the working directory; `.env` is stored at the repo root (source checkout) or current directory (PyPI install).

## Prerequisites & Setup

Run the interactive wizard on first use (or anytime via `--setup`):

```bash
python main.py --setup
```

Credentials are optional. See the table for available fallbacks. Environment variables override `.env`.

For 2012–2024 fires, if the FEDS-MTBS archive remains unreachable after retries, the event ends in `error` instead of using a guessed 15-day window. Set `FIREDATAFORGE_LAZY_FETCH=0` for offline-only archive lookup.

| Dependency | Config | Unlocks | Fallback if absent |
|------------|--------|---------|--------------------|
| Google Earth Engine | `earthengine authenticate` + `set_project` (optional `EARTHENGINE_PROJECT`) | `elevation`, `terrain_rgb`, `building_height`, `landcover`, `lai_*`, `sentinel2_rgb` | Those layers skipped |
| NASA FIRMS key | `FIRMS_MAP_KEY` ([free key](https://firms.modaps.eosdis.nasa.gov/api/map_key/)) | `frp_daytime`, `frp_nighttime` (any year via Area API) | Pre-2025 uses FEDS firepix; else local `datasets/FIRMS/` CSVs or skipped |
| FEDS-MTBS archive | Optional `datasets/FEDS25MTBS/` | `burn_perimeter`, `fireline`, `fireline_max_frp`, masked FRP, tight window | Auto-streamed per fire from [Zenodo](https://doi.org/10.5281/zenodo.20187962) into `cache/` |
| None | — | `canopy_bulk_density`, `canopy_cover`, `wui`, `recent_burn`, `hrrr` | Public services; HRRR starts 2014-09-30 (CONUS) / 2018-09-17 (AK) |

**On-disk buckets:**
- `datasets/` (**user-managed**): full archives downloaded explicitly via the wizard or by hand. Never auto-deleted.
- `cache/` (**software-managed**): per-fire GeoPackages, FIRMS slices, HRRR GRIBs, WUI tiles, and `mtbs_firelist.csv` fetched on demand. Safe to delete anytime. Readers always check `datasets/` before `cache/`.

<details>
<summary><strong>Manual setup</strong> (without the wizard)</summary>

```bash
# Google Earth Engine
earthengine authenticate
earthengine set_project <YOUR-PROJECT-ID>

# NASA FIRMS Area API key (env or .env)
export FIRMS_MAP_KEY=your-map-key-here

# Optional: override fire-name/acreage lookup order (default: feds,mtbs,live; live is always appended)
export FIREDATAFORGE_METADATA_PRIORITY=feds,mtbs,live
```

</details>

## Quick Start & Usage

```bash
# Stage the 8 example fires + events.txt from Zenodo (optional)
python main.py --fetch-examples

# Process one event by MTBS Event ID (Saddleridge 2019)
python main.py CA3432611848120191010

# Batch processing (file or comma-separated IDs)
python main.py --batch events.txt -w 4 -o output/
python main.py --batch CA123,CA456,CA789 --workers 3
```

Any valid MTBS Event ID works — unknown IDs are resolved live from [mtbs.gov](https://www.mtbs.gov/). Batch runs write `output/batch_summary.json`.

**Exit status:** Non-zero on event `"error"`, or when at least one requested layer failed and none succeeded (under `--only`, only the current run's layers count). Batch mode exits non-zero only when every event failed.

<details>
<summary><strong>CLI options &amp; <code>--only</code> features</strong></summary>

| Option | Description | Default |
|--------|-------------|---------|
| `--batch` | File path or comma-separated event IDs | - |
| `--setup` | Run interactive credential wizard and exit | - |
| `--build-firelist` | Download full MTBS archive to `cache/mtbs_firelist.csv` and exit | - |
| `--fetch-examples` | Stage the 8 example fires from Zenodo ([doi:10.5281/zenodo.20743743](https://doi.org/10.5281/zenodo.20743743)) and exit | - |
| `-w, --workers` | Parallel events in batch mode | 1 |
| `--layer-workers` | Concurrent layer downloads per event | 5 |
| `-r, --resolution` | Spatial resolution (m) | 30 |
| `-b, --buffer` | Margin around fire extent (m) | 600 |
| `--aoi-mode` | `tight` (projected perimeter extent) or `bbox` (legacy lon/lat envelope) | tight |
| `-c, --crs` | Projected/metric target CRS | `EPSG:5070` (`EPSG:3338` in AK) |
| `-o, --output_dir` | Output directory | `output` |
| `-t, --interpolation` | Intermediate SDF perimeter frames between timesteps | 0 |
| `--cache_dir` | Root directory for on-the-fly caches | `cache` |
| `--only` | Comma-separated subset of features to run | all |
| `-v, --verbose` | Verbose logging | False |

**`--only` layer names** (each matches an output filename stem; groups are built and replaced as a whole, and any member name selects its group: `landfire` = `canopy_bulk_density,canopy_cover`, `hrrr` = `r2,u10,v10`, `lai` = `lai_tc,lai_prefire,lai_peak,lai_prefire_source`):

`burn_perimeter`, `fireline`, `fireline_max_frp`, `frp_daytime`, `frp_nighttime`, `elevation`, `terrain_rgb`, `canopy_bulk_density`, `canopy_cover`, `recent_burn`, `building_height`, `landcover`, `lai_tc`, `lai_prefire`, `lai_peak`, `lai_prefire_source`, `sentinel2_rgb`, `wui`, `r2`, `u10`, `v10`.

```bash
python main.py CA3432611848120191010 -r 10 -v                       # 10 m grid
python main.py CA3432611848120191010 -t 3                           # 3 interpolated frames
python main.py CA3432611848120191010 --only frp_daytime,hrrr        # partial rerun
```

</details>

**Grid & CRS rules:**
- `--crs` must be projected/metric (`EPSG:4326` is rejected up front). Unset `--crs` defaults to `EPSG:5070` (CONUS) or `EPSG:3338` (Alaska); an explicit `--crs` overrides all events. `--only` refuses to mix grids/windows in an existing directory.
- `--aoi-mode tight` projects the FEDS perimeter before taking bounds (avoiding rotated-bbox inflation). Events without a FEDS perimeter fall back to `bbox` (recorded in `task_summary.json`). To reproduce pre-0.3 paper grids (e.g. Palisades `572×716`), pass `--aoi-mode bbox --buffer 100`.

## Output & Python API

Each event writes compressed `.npz` files and `task_summary.json` under `output/<event_id>/`:

```
output/CA3432611848120191010/
├── task_summary.json       # Per-layer status (ok / skipped / failed), stale_files, metadata
├── task_info.npz           # ProcessingTask configuration
├── coordinates.npz         # 1-D x/y pixel centers + GeoReference (CRS, WKT2, transform)
├── burn_perimeter.npz      # (T, H, W) bool
├── fireline.npz            # (T, H, W) bool
├── fireline_max_frp.npz    # (T, H, W) float32
├── frp_daytime.npz         # (T, H, W) float32
├── frp_nighttime.npz       # (T, H, W) float32
├── elevation.npz           # (1, H, W) int16
├── terrain_rgb.npz         # (1, H, W, 3) uint8
├── canopy_bulk_density.npz # (1, H, W) int16
├── canopy_cover.npz        # (1, H, W) int16
├── recent_burn.npz         # (1, H, W) float (NaN = unburned)
├── building_height.npz     # (1, H, W) float
├── landcover.npz           # (1, H, W) int16
├── lai_prefire.npz         # (1, H, W) float32, pre-fire HLS SL2P LAI
├── lai_prefire_source.npz  # (1, H, W) uint8, window used per cell
├── lai_peak.npz            # (1, H, W) float32, 360 d pre-fire peak LAI
├── lai_tc.npz              # (1, H, W) float32, 2020 snapshot
├── sentinel2_rgb.npz       # (1, H, W, 3) uint8
├── wui.npz                 # (1, H, W) uint8
└── r2.npz, u10.npz, v10.npz # (T, h, w) float on coarser ~500 m HRRR grid
```

A full run removes managed layers it did not regenerate. `--only` keeps unselected layers. In scripts, use `firedataforge.io.current_files(event_dir)` to skip stale layers.

### Pre-fire LAI

`--only lai` writes four layers on the task grid. Imagery stops at 00:00 UTC of the ignition day.

| File | Content |
|------|---------|
| `lai_prefire.npz` | Main LAI input. SL2P LAI of each clear HLS v2.0 L30/S30 observation, per-pixel median over the 30 days before ignition, then the mean of valid 30 m pixels per cell. Cells without a 30 d value use the 60 d, then the 90 d median. HLS water is `0`. |
| `lai_prefire_source.npz` | Window behind each `lai_prefire` cell: `0` no observation (LAI `0`), `1` 30 d, `2` 60 d, `3` 90 d, `4` water. |
| `lai_peak.npz` | Largest LAI of six consecutive 60 d windows over the 360 days before ignition (median reflectance of ≥ 2 clear observations, then SL2P). For comparison and sensitivity checks. |
| `lai_tc.npz` | The 2020 Sentinel-2 LAI snapshot (`lai.npz` before 0.3.1). For comparison only. |

SL2P uses the LEAF-Toolbox generic Landsat-8 network (commit `607a3c3`, MIT) with NBAR geometry; its weights are bundled, so no extra Earth Engine asset is needed. The LAI is effective (green) LAI. `lai_prefire.note` records `missing_fraction_30d` (land cells, HLS water excluded), the source shares, scene counts per window, the cutoff and the weight provenance. Fires without HLS imagery in the 90 days before ignition (HLS starts in 2013) skip the group.

### Reading & Running from Python

```python
import json, numpy as np
from firedataforge import forge_event, get_fire_info, get_task_info, load_numpy, ProcessingArgs

# Raw NumPy read (no firedataforge required)
f = np.load("output/CA3432611848120191010/frp_daytime.npz")
cube, meta = f["data"], json.loads(str(f["meta"]))

# Typed DataLayer read (defined in stdlib-only firedataforge/schemas.py)
elev = load_numpy("output/CA3432611848120191010/elevation.npz")
coords = load_numpy("output/CA3432611848120191010/coordinates.npz")
x, y = coords.data              # (W,), (H,) top-to-bottom
geo = coords.georeference       # crs, crs_wkt, crs_proj4, bounds, shape, transform

# Run the pipeline programmatically
summary = forge_event("CA3432611848120191010", ProcessingArgs(resolution=30))
```

[`firedataforge/schemas.py`](firedataforge/schemas.py) uses only the Python standard library (`DataLayer`, `GeoReference`, `FireEvent`, `ProcessingTask`, `ProcessingArgs`, `SCHEMA_VERSION = "3.0"`), so downstream code can vendor or import it without geo dependencies.

### Visualization, GeoTIFF & Examples

```bash
python plot.py CA3432611848120191010                 # overview + channels + time series (--mode, --pdf, --show, --batch)
python to_geotiff.py output/                         # export canonical .npz -> <event_id>/geotiff/<name>.tif
python examples/ml_dataloader.py output              # PyTorch Dataset stacking static layers into (C, H, W)
python examples/fire_spread_demo.py output/<event>   # NumPy cellular fire-spread demo
```

GeoTIFF exports carry pixels, CRS, affine transform, and per-band timestamps, while `.npz` remains canonical for full metadata (`note`, `categories`, provenance). See [`validation/README.md`](validation/README.md) and [`benchmark/README.md`](benchmark/README.md) for quantitative validation and timing scripts.

<details>
<summary><strong>Version history (0.3.1 / 0.3 / 0.2)</strong></summary>

- **Changed in 0.3.1:** `--only lai` builds the [pre-fire LAI](#pre-fire-lai) group. `lai.npz` is renamed `lai_tc.npz`; rebuilding the group removes the old file, and readers never treat it as current.
- **Changed in 0.3 (`SCHEMA_VERSION = "3.0"`):** Values and timestamps changed. Regenerate older outputs before combining them with new ones.
  - All timestamps standardized to UTC.
  - Pre-fire LANDFIRE selected per fire year directly from USGS image services (no GEE); post-fire border fills tracked in `note`. Pre-fire Sentinel-2 window (`-180 d`, fallback `-365 d`).
  - VIIRS FRP averaged over contributing satellites and normalized inside the perimeter; `fireline_max_frp` matches its frame's own day/night overpass.
  - Alaska support (`EPSG:3338`, HRRR-Alaska 3-hourly, wind rotated to task CRS).
  - Partial reruns record `stale_files` + `run_counts`; `--only` exits non-zero when all requested layers fail.
- **Changed in 0.2 (`SCHEMA_VERSION = "2.0"`):** Introduced compressed `.npz` layers.

</details>

<details>
<summary><strong><code>task_summary.json</code> schema, HRRR grid notes &amp; repository layout</strong></summary>

```json
{
  "event_id": "CA3432611848120191010",
  "name": "SADDLERIDGE", "year": 2019, "status": "partial",
  "crs": "EPSG:5070", "resolution_m": 30, "shape": [299, 376],
  "buffer_m": 600, "aoi_mode_requested": "tight", "aoi_mode_effective": "tight",
  "t_start": "2019-10-01T08:00:00", "t_end": "2019-10-12T08:00:00",
  "t_end_estimated": false,
  "layers": {
    "elevation": {"status": "ok", "files": ["elevation.npz"]},
    "hrrr": {"status": "failed", "reason": "...", "stale_files": ["r2.npz", "u10.npz", "v10.npz"]}
  },
  "run_counts": {"ok": 1, "skipped": 0, "failed": 1},
  "counts": {"ok": 1, "skipped": 0, "failed": 1}
}
```

- `counts` summarizes the whole directory; `run_counts` summarizes only the latest invocation.
- **HRRR grid & coverage:** `r2`/`u10`/`v10` share `bounds` and `crs` on a coarser ~500 m grid (`current_resolution`; derive their grid from `bounds` + array shape, not `coordinates.npz`). Wind vectors `(u10, v10)` are rotated onto the task CRS axes (`+x` right, `+y` up). Events outside CONUS + Alaska (e.g., Hawaii, Puerto Rico) exit with `"status": "excluded"`.

```
main.py, plot.py, to_geotiff.py
firedataforge/
├── schemas.py, constants.py, config.py, errors.py
├── events.py, io.py, geotiff.py, pipeline.py, cli.py
├── examples.py, remote_archive.py, progress.py
└── sources/ (mtbs, feds, frp, gee, sl2p, landfire, weather, wui, nifc)
```

</details>

## Resampling, FRP Splat & Temporal Alignment

Every source is reprojected to the target CRS using a fixed, direction-independent rule by data type (each `.npz` records both `native_resolution` and `current_resolution` in meters so scale mismatches stay explicit):

| Data type | Layers | Method | Notes |
|-----------|--------|--------|-------|
| Continuous raster | `elevation`, `canopy_*`, `lai_tc`, `r2`, `u10`, `v10` | Bilinear | Smooth; upsampling coarse sources (e.g. 3 km HRRR) adds no real detail |
| HLS composite | `lai_prefire`, `lai_peak` | Mean of valid 30 m pixels | `lai_prefire_source` records the window for `lai_prefire` only |
| Categorical raster | `landcover`, `wui` | Nearest neighbour | Preserves discrete classes and narrow features (e.g. WUI strips) |
| RGB display | `sentinel2_rgb`, `terrain_rgb` | Nearest / bilinear | Visualization layers |
| Vector polygon | `burn_perimeter`, `fireline` | Rasterize (`all_touched`) | Keeps thin firelines intact on coarse grids |
| Building footprints | `building_height` | Area-weighted mean | Footprint-weighted pixel average |
| Point mass | `frp_daytime`, `frp_nighttime` | Mass-preserving Gaussian splat | Conserves radiative power inside perimeter (below) |
| Point max | `fireline_max_frp` | Per-segment nearby max | Preserves peak observed MW along active fireline |

### Mass-preserving Gaussian splat (VIIRS FRP)

Each detection `F` (MW) is spread over a Gaussian kernel of `σ = (375 m / resolution) / 2` pixels (`σ = 6.25 px`, FWHM ≈ 441 m at 30 m) on a square window of radius `⌈3σ⌉` with weights `w = exp(-d² / (2σ²))`. Weights are normalized over the full kernel (not just in-bounds pixels, preventing boundary pile-up). When a FEDS perimeter exists, weights outside it are zeroed *before* normalization so `F` stays inside the perimeter; detections > 187.5 m outside are dropped. For FIRMS, detections are averaged across the satellites that actually contribute to the grid/perimeter in each half-day (matching S-NPP-only firepix).

### Nodata Sentinels & Temporal Cursor

| Layer(s) | dtype | Absent / Nodata Sentinel |
|----------|-------|--------------------------|
| `elevation`, `canopy_*`, `lai_tc`, `building_height` | int16 / float | `0` (no NaN; LANDFIRE records mapped fraction in `note['coverage']`) |
| `lai_prefire`, `lai_peak` | float32 | `0` for water or no observation (no NaN) |
| `lai_prefire_source` | uint8 | `0` = no observation (a class, not a nodata value); `4` = water |
| `landcover` | int16 | `0` (classes are 10–100) |
| `wui` | uint8 | `0` = water/nodata; `255` = missing tile (`note['missing_tiles']`); classes 1–8 |
| `recent_burn` | float | `NaN` = unburned in lookback window |
| `frp_*`, `fireline_max_frp` | float | `0` = no active fire |
| `burn_perimeter`, `fireline` | bool | `False` = outside / inactive |
| `r2`, `u10`, `v10` | float | Dense over CONUS & AK; missing archive hours omitted and logged in `data_gaps.json` |
| `sentinel2_rgb`, `terrain_rgb` | uint8 | `0` where mosaic has no pixel |

**Temporal alignment:** Time-varying layers store only observed frames (`data[i]` paired with UTC naive `timestamps[i]`) at their native cadences. Consumers read via a per-source datetime cursor (`max timestamps[i] <= t`), so missing overpasses or HRRR gaps hold the previous observation and never leak future frames. FEDS half-day labels (`00:00` night / `12:00` day) are shifted to overpass UTC (`label + 1.5 h - lon/15 h`, rounded to the hour, capped west of `157.5° W`), aligning perimeters, firepix/FIRMS FRP, and HRRR analyses on one UTC clock.

## Events & Dataset Details

### Example & Evaluation Fire Events

`python main.py --fetch-examples` stages these 8 fires (archived at [doi:10.5281/zenodo.20743743](https://doi.org/10.5281/zenodo.20743743)) and writes `events.txt`:

| Fire | Year | State | MTBS Event ID | Burned Area (ac) | Active Window (UTC) | Grid (30 m, tight, 600 m buf) |
|------|------|-------|---------------|------------------|---------------------|-------------------------------|
| Black Forest | 2013 | CO | `CO3901210474920130611` | 11,885 | 2013-06-11 → 06-13 | 355 × 455 |
| Tubbs | 2017 | CA | `CA3859812261820171009` | 36,981 | 2017-10-09 → 10-15 | 673 × 669 |
| Spring Creek | 2018 | CO | `CO3749610529120180627` | 107,108 | 2018-06-28 → 07-10 | 1171 × 921 |
| Camp | 2018 | CA | `CA3982012144020181108` | 153,687 | 2018-11-08 → 11-20 | 1090 × 1308 |
| Saddleridge | 2019 | CA | `CA3432611848120191010` | 9,654 | 2019-10-01 → 10-12 | 299 × 376 |
| East Troublesome | 2020 | CO | `CO4020310623920201014` | 188,924 | 2020-10-14 → 10-24 | 907 × 1580 |
| Palisades | 2025 | CA | `CA3406811855120250107` | 23,448 † | 2025-01-07 → 01-11 | 471 × 679 |
| Eaton | 2025 | CA | `CA3419211810520250108` | 14,021 † | 2025-01-08 → 01-10 | 336 × 476 |

*† Provisional Initial Assessment acreage (`PROVISIONAL_IA` in `firedataforge/sources/mtbs.py`); 375 m FEDS VIIRS perimeters are larger (~31.8k ac Palisades, ~18.6k ac Eaton).*

To find other IDs, use the [MTBS Data Explorer](https://www.mtbs.gov/viewer/) or run `python main.py --build-firelist` and search `cache/mtbs_firelist.csv`. Event ID format: `{STATE}{LAT×1000:05d}{LON×1000:06d}{YYYYMMDD}` (e.g. `CA3432611848120191010`).

### LANDFIRE Version

Each fire uses the newest USGS LANDFIRE image-service version older than its ignition year (no credentials):

| Ignition Year | Version | `pre_fire` |
|---------------|---------|------------|
| ≤ 2016 | LF2016 | `false` (no older service; may show burn) |
| 2017–2023 | LF2016 | `true` |
| 2024 | LF2023 | `true` |
| 2025 | LF2024 | `true` |
| ≥ 2026 | LF2025 | `true` |

LF2016 stops at the US border; unmapped cells are filled from LF2023 (`filled_from`, `filled_fraction` in `note`, `base_pre_fire` keeps the table value, and `pre_fire` becomes `false` unless LF2023 also predates the fire). Note that `landcover` (2021), `lai_tc` (2020), and `wui` (ca. 2020) are fixed single-year snapshots.

<details>
<summary><strong>FEDS-MTBS, FIRMS, WorldCover &amp; Global WUI reference details</strong></summary>

- **Event resolution order:** FEDS GeoPackage supplies bounds and active window (`t_start`/`t_end`); name/acreage resolve via `FEDS-MTBS fire list` (`fireslist_examples.csv` / `fireslist_FEDS25MTBS_2012-2024.geojson`, 7,739 fires) → `cache/mtbs_firelist.csv` (~30k MTBS fires) → live `mtbs.gov` → fallback to Event ID. When the archive has no GeoPackage for the fire (e.g. pre-2012 / post-2024), `t_end` falls back to `t_start + 15 days` (`t_end_estimated: true`), FEDS layers skip, and other layers grid on the MTBS bbox.
- **FEDS-MTBS streaming:** Individual `.gpkg` files and yearly firepix CSVs are byte-range fetched on demand from Zenodo into `cache/FEDS25MTBS/`. Use `--setup` to download the full archive for offline use.
- **FIRMS (VIIRS S-NPP + NOAA-20, SP + NRT):** Streamed in ≤5-day chunks via `FIRMS_MAP_KEY` and cached in `cache/FIRMS/<event_id>.csv`. Offline fallback scans `datasets/FIRMS/` for `fire_archive_SV-C2_*.csv` and `fire_nrt_SV-C2_*.csv`.
- **Global WUI (EQUI7, 10 m):** Required tiles (~32 KB each) are byte-range streamed from SILVIS Lab `NA.zip` into `cache/GlobalWUI/X..._Y.../WUI.tif`, or read locally from `datasets/GlobalWUI/`.
- **ESA WorldCover classes (`landcover`):** `10` Tree, `20` Shrubland, `30` Grassland, `40` Cropland, `50` Built-up, `60` Bare/Sparse, `70` Snow/Ice, `80` Water, `90` Wetland, `95` Mangroves, `100` Moss/Lichen.
- **Global WUI classes (`wui`):** `1` Forest/Shrub/Wetland Intermix, `2` Forest/Shrub/Wetland Interface, `3` Grassland Intermix, `4` Grassland Interface, `5` Non-WUI Forest/Shrub/Wetland, `6` Non-WUI Grassland, `7` Non-WUI Urban, `8` Non-WUI Other, `0` Water/NoData, `255` Missing Tile.

</details>

## Data Provenance & Citations

All Earth Engine layers use Google Earth Engine ([Gorelick et al. 2017](https://doi.org/10.1016/j.rse.2017.06.031)).

| Output Feature(s) | Source & Primary Citation | Version / Asset ID or Endpoint |
|---|---|---|
| `burn_perimeter`, `fireline`, `fireline_max_frp` | FEDS — Chen et al. 2022, *Sci. Data*, [doi:10.1038/s41597-022-01343-0](https://doi.org/10.1038/s41597-022-01343-0) | FEDS-MTBS (2012–2024), Zenodo [doi:10.5281/zenodo.20187962](https://doi.org/10.5281/zenodo.20187962) |
| `frp_daytime`, `frp_nighttime` | NASA FIRMS — Davies et al. 2009, [doi:10.1109/TGRS.2008.2002076](https://doi.org/10.1109/TGRS.2008.2002076); VIIRS 375 m, Schroeder et al. 2014, [doi:10.1016/j.rse.2013.12.008](https://doi.org/10.1016/j.rse.2013.12.008) | VIIRS S-NPP + NOAA-20 Collection 2; FIRMS Area API |
| *(event keys)* | MTBS — Eidenshink et al. 2007, [doi:10.4996/fireecology.0301003](https://doi.org/10.4996/fireecology.0301003) | mtbs.gov burn records |
| `elevation`, `terrain_rgb` | USGS 3DEP — U.S. Geological Survey 2015 | GEE `USGS/3DEP/1m`, gaps from `USGS/3DEP/10m_collection` |
| `canopy_bulk_density`, `canopy_cover` | LANDFIRE LF2016/2023/2024/2025 — USGS/USDA, [landfire.gov](https://www.landfire.gov/) | USGS `lfps.usgs.gov/arcgis/rest/services/Landfire_LF<year>/LF<year>_{CBD,CC}_{CONUS,AK}` |
| `recent_burn` | NIFC InteragencyFirePerimeterHistory | ArcGIS `services3.arcgis.com/T4QMspbfLg3qTGWY` |
| `r2`, `u10`, `v10` | NOAA HRRR — Dowell et al. 2022, [doi:10.1175/WAF-D-21-0151.1](https://doi.org/10.1175/WAF-D-21-0151.1); Herbie, Blaylock 2026, [doi:10.5281/zenodo.18902673](https://doi.org/10.5281/zenodo.18902673) | HRRR v4, AWS NODD archive |
| `building_height` | GlobalBuildingAtlas — Zhu et al. 2025, *ESSD*, [doi:10.5194/essd-17-6647-2025](https://doi.org/10.5194/essd-17-6647-2025) | GEE `projects/sat-io/open-datasets/GLOBAL_BUILDING_ATLAS` ([doi:10.14459/2025mp1782307](https://doi.org/10.14459/2025mp1782307)) |
| `landcover` | ESA WorldCover — Zanaga et al. 2022, [doi:10.5281/zenodo.7254221](https://doi.org/10.5281/zenodo.7254221) | GEE `ESA/WorldCover/v200` (2021) |
| `lai_prefire`, `lai_peak`, `lai_prefire_source` | HLS v2.0 — Claverie et al. 2018, [doi:10.1016/j.rse.2018.09.002](https://doi.org/10.1016/j.rse.2018.09.002); SL2P — Weiss & Baret 2016 (ESA S2ToolBox ATBD), via [LEAF-Toolbox](https://github.com/rfernand387/LEAF-Toolbox) | GEE `NASA/HLS/HLSL30/v002`, `NASA/HLS/HLSS30/v002`; LEAF-Toolbox `607a3c3` Landsat-8 network (bundled) |
| `lai_tc` | Sentinel-2 LAI — Mukherjee & Chakraborty 2026, [doi:10.21203/rs.3.rs-8970245/v1](https://doi.org/10.21203/rs.3.rs-8970245/v1) | GEE `projects/tc-global-urban/assets/LAI_Grid_30deg_*` (2020) |
| `sentinel2_rgb` | Sentinel-2 — Drusch et al. 2012, [doi:10.1016/j.rse.2011.11.026](https://doi.org/10.1016/j.rse.2011.11.026) | GEE `COPERNICUS/S2_SR_HARMONIZED` (pre-ignition only) |
| `wui` | Global WUI — Schug et al. 2023, *Nature*, [doi:10.1038/s41586-023-06320-0](https://doi.org/10.1038/s41586-023-06320-0) | SILVIS Lab GlobalWUI (EQUI7, ca. 2020) |

## Citation

If you use FireDataForge in your research, please cite the IEEE IRI 2026 paper ([doi:10.1109/IRI69576.2026.00103](https://doi.org/10.1109/IRI69576.2026.00103), Green OA: [arXiv:2606.21198](https://arxiv.org/abs/2606.21198)):

```bibtex
@inproceedings{xia2026firedataforge,
    address = {Seattle, WA, USA},
    archiveprefix = {arXiv},
    author = {Zeyu Xia and Lexie Chen and Ye Liu and Huilin Huang},
    booktitle = {2026 IEEE International Conference on Information Reuse and Integration for Data Science (IEEE IRI 2026)},
    doi = {10.1109/IRI69576.2026.00103},
    eprint = {2606.21198},
    keywords = {Wildfire research, Geospatial data fusion, Fire behavior simulation, Data reuse, Information retrieval},
    language = {English},
    month = jul,
    pages = {528--531},
    primaryclass = {cs.CE},
    publisher = {IEEE},
    title = {FireDataForge: A Unified Framework for Multi-Source Wildfire Data Retrieval and Integration},
    year = {2026}
}
```

Software DOI: [doi:10.5281/zenodo.20744739](https://doi.org/10.5281/zenodo.20744739) | Reproducibility bundle: [doi:10.5281/zenodo.20743743](https://doi.org/10.5281/zenodo.20743743) (see [`CITATION.cff`](CITATION.cff)).

## Acknowledgements & License

Supported by the University of Virginia's Environmental Institute. PNNL is operated by DOE by the Battelle Memorial Institute under contract DE-AC05-76RL01830. Contains modified Copernicus Sentinel data (2015–2026) used to derive `sentinel2_rgb`.

License: [MIT](LICENSE).
