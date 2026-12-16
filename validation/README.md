# Quantitative Validation

Validation checks for finished event directories (`output/<event_id>/`).

## Run

```bash
# Validate events in events.txt -> output/validation_metrics.csv
python validation/run_validation.py --events events.txt --output-dir output

# Or pass event IDs directly
python validation/run_validation.py CA3432611848120191010 CO4020310623920201014
```

Events built with a custom pipeline `--cache_dir` need the same directory here (`--cache-dir`), so that `frp_conservation` reads the same fire points.

## Metrics

Each event produces one CSV row with `<metric>.<field>` columns:

| Metric | What it checks |
| ------ | -------------- |
| `reprojection` | Round-trip pixel-center error (`target CRS -> EPSG:4326 -> target CRS`, meters). |
| `frp_conservation` | Unmasked re-splat of VIIRS fire points (FIRMS averaged over satellites) vs. summed point FRP (`rel_error`, edge clipping loss) and independent in-grid Gaussian mass (`rel_error_vs_expected`, the real conservation check, expected `~0`). |
| `categorical_landcover` | Overall accuracy of `landcover` vs. majority-aggregated native ESA WorldCover (10 m), with the compared pixel count (`n`) and grid share (`coverage`). |
| `categorical_wui` | Overall accuracy of `wui` vs. majority-aggregated native GlobalWUI (10 m). |
| `continuous_elevation` | RMSE / MAE of `elevation` vs. mean-aggregated native 3DEP DEM. |
| `registration_elevation` | Sub-pixel alignment offset in meters (`shift_x_m`, `shift_y_m`, `shift_m`) between `elevation` and mean-aggregated native 3DEP via phase correlation. |

Native references are aggregated independently (majority for categorical, mean for continuous) by re-fetching from Earth Engine (`landcover`, `elevation`, tiled for large events) or re-reading local GlobalWUI tiles (`wui`). Unavailable backends return `{}`, as do layers that `task_summary.json` lists as failed or stale, without blocking other metrics.

Building height is omitted because it is rasterized directly from vector footprints (no independent native raster exists). Temporal alignment is omitted because the per-source datetime cursor enforces `timestamp <= t` by construction.

## Legacy Reference Results (8 Evaluation Events)

Archived in the Zenodo reproducibility artifact ([doi:10.5281/zenodo.20743743](https://doi.org/10.5281/zenodo.20743743)):

> **Pre-0.3 baseline:** Generated with `--aoi-mode bbox --buffer 100` (e.g., Palisades `572×716`, now `471×679`) and pre-0.3 summed-satellite FRP. Passing `--aoi-mode bbox --buffer 100` reproduces the grids, not the 0.3 satellite-averaged FRP values.

| Event | MTBS Event ID | Grid (H×W) | Reproj. RMSE (m) | FRP cons. err. | Land cover OA | WUI OA | Elevation RMSE / MAE (m) | Registration (px) |
|-------|---------------|-----------|------------------|----------------|---------------|--------|--------------------------|-------------------|
| Palisades 2025 | `CA3406811855120250107` | 572×716 | 2.8×10⁻⁹ | 0.006% | 0.945 | 0.998 | 4.71 / 3.07 | 0.67 |
| Eaton 2025 | `CA3419211810520250108` | 396×519 | 2.9×10⁻⁹ | 0.029% | 0.932 | 0.999 | 7.64 / 5.36 | 0.66 |
| Saddleridge 2019 | `CA3432611848120191010` | 361×388 | 2.9×10⁻⁹ | <0.001% | 0.922 | 0.998 | 4.64 / 2.83 | 0.28 |
| Tubbs 2017 | `CA3859812261820171009` | 848×681 | 3.0×10⁻⁹ | <0.001% | 0.950 | 0.997 | 3.88 / 2.60 | 0.49 |
| Camp 2018 | `CA3982012144020181108` | 1397×1448 | 3.0×10⁻⁹ | <0.001% | 0.947 | 0.998 | 4.21 / 2.63 | 0.23 |
| Spring Creek 2018 | `CO3749610529120180627` | 1194×944 | 2.9×10⁻⁹ | <0.001% | 0.969 | 0.999 | 3.52 / 2.36 | 0.37 |
| Black Forest 2013 | `CO3901210474920130611` | 369×462 | 3.0×10⁻⁹ | <0.001% | 0.938 | 0.998 | 0.97 / 0.73 | 0.49 |
| East Troublesome 2020 | `CO4020310623920201014` | 1016×1602 | 3.0×10⁻⁹ | <0.001% | 0.949 | 0.999 | 4.58 / 3.11 | 0.21 |
| **Mean (n=8)** | — | — | **2.9×10⁻⁹** | **0.004%** | **0.944** | **0.998** | **4.27 / 2.84** | **0.43** |

Summary notes:

- **Reprojection:** Max pixel error `≤ 1.2×10⁻⁸ m` across all events.
- **FRP conservation:** `rel_error_vs_expected ≤ 0.03%`. Raw `rel_error` vs. summed points is expected to be non-zero whenever unmasked detections near the grid edge clip against the 570 m splat radius (frequent under the legacy 100 m buffer; the current 600 m buffer covers detections inside the perimeter, though unmasked exterior detections can still clip).
- **Registration:** Phase-correlation shifts stay sub-pixel (`≤ 0.67 px`, `≤ 20 m` at 30 m), which includes bilinear-vs-mean aggregation differences and serves as an upper bound corroborated by the 4.27 m mean elevation RMSE.
