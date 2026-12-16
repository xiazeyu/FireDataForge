"""Fail-soft per-event and batch orchestration + task summaries."""

import json
import logging
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Optional

from pyproj import CRS
from tqdm import tqdm

from firedataforge.config import _firms_map_key, gee_ready
from firedataforge.constants import (
    DEFAULT_FIRE_WINDOW_DAYS, FIRELIST_CACHE_NAME, LAI_LAYERS, RETIRED_FILES,
)
from firedataforge.errors import LayerUnavailable
from firedataforge.events import OutsideHrrrCoverage, get_fire_info, get_task_info
from firedataforge.io import (
    DATA_EXT, SUMMARY_NAME, _atomic_write_json, _file_lock,
    layer_files, load_numpy, read_summary, save_coordinates, save_numpy,
)
from firedataforge.sources.feds import (
    find_event_gpkg, interpolate_burn_perimeter, process_feds25mtbs,
    process_fireline, process_fireline_max_frp,
)
from firedataforge.sources.frp import process_fireline_frp_points, process_frp
from firedataforge.sources.gee import (
    download_building_height, download_eca, download_lai, download_sentinel2_rgb,
    download_terrain_rgb, download_usgs,
)
from firedataforge.sources.landfire import download_landfire
from firedataforge.sources.nifc import download_nifc_perimeters
from firedataforge.sources.weather import download_hrrr, write_data_gap_log
from firedataforge.sources.wui import download_globalwui
from firedataforge.schemas import DataLayer, ProcessingArgs

log = logging.getLogger(__name__)


GEE_LAYERS = {"elevation", "building_height", "landcover", "lai",
              "sentinel2_rgb", "terrain_rgb"}

# Layers that cannot be produced at all without the local FEDS archive.
FEDS_ONLY_LAYERS = {"fireline"}  # burn_perimeter / fireline_max_frp handled separately

LAYER_MAX_ATTEMPTS = 3

# Map multi-layer outputs (landfire, hrrr, lai) back to their builder key for --only.
# A group is ok only when all of its members were produced.
LAYER_ALIASES = {
    "canopy_bulk_density": "landfire",
    "canopy_cover": "landfire",
    "r2": "hrrr",
    "u10": "hrrr",
    "v10": "hrrr",
    **{name: "lai" for name in LAI_LAYERS},
}


def _normalize_layers(result: Any) -> list[DataLayer]:
    """Coerce a builder result (``DataLayer`` | list | ``None``) into a list."""
    if result is None:
        return []
    if isinstance(result, list):
        return [layer for layer in result if layer is not None]
    return [result]


def _write_task_summary(output_dir: str, event_id: str, summary: dict) -> str:
    """Write ``<output_dir>/<event_id>/task_summary.json`` and return its path."""
    event_dir = os.path.join(output_dir, event_id)
    os.makedirs(event_dir, exist_ok=True)
    path = os.path.join(event_dir, "task_summary.json")
    return _atomic_write_json(path, summary)


def _crs_equal(a: Any, b: Any) -> bool:
    """Compare two CRS specs semantically, falling back to case-insensitive text."""
    if a == b:
        return True
    try:
        return CRS.from_user_input(a) == CRS.from_user_input(b)
    except Exception:
        return str(a).strip().upper() == str(b).strip().upper()


def _iso_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.isoformat()
    return str(val)


def _task_descriptor_from_disk(event_dir: str) -> tuple[Optional[dict[str, Any]], bool]:
    """Read grid/window descriptors from on-disk ``task_info.npz``.

    Returns ``(descriptor_or_None, exists_on_disk)``.
    """
    ti_path = os.path.join(event_dir, f"task_info{DATA_EXT}")
    if not os.path.exists(ti_path):
        return None, False
    try:
        layer = load_numpy(ti_path)
        if not layer.data or not isinstance(layer.data[0], dict):
            return None, True
        raw = layer.data[0]
        return {
            "crs": raw.get("crs"),
            "shape": list(raw["shape"]) if raw.get("shape") is not None else None,
            "bounds": list(raw["bounds"]) if raw.get("bounds") is not None else None,
            "resolution_m": raw.get("resolution"),
            "t_start": _iso_str(raw.get("t_start")),
            "t_end": _iso_str(raw.get("t_end")),
        }, True
    except Exception:
        return None, True


# What has to match before layers from two runs may share a directory.
_DESCRIPTOR_KEYS = ("crs", "shape", "bounds", "resolution_m", "t_start", "t_end")


def _descriptor_clashes(prev: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Return keys where ``prev`` and ``current`` grid/time descriptors differ."""
    clashes: dict[str, Any] = {}
    for k in _DESCRIPTOR_KEYS:
        pv = prev.get(k)
        cv = current.get(k)
        if pv is None or cv is None:
            continue
        if k == "crs":
            if not _crs_equal(pv, cv):
                clashes[k] = pv
        elif pv != cv:
            clashes[k] = pv
    return clashes


def _managed_layers(event_dir: str, prev_layers: dict) -> dict[str, str]:
    """Map existing managed paths to builder keys."""
    owners = {name + DATA_EXT: LAYER_ALIASES.get(name, name) for name in AVAILABLE_LAYERS}
    owners.update(RETIRED_FILES)
    builders = set(owners.values())
    for key, entry in prev_layers.items():
        # Older partial runs also inventoried arbitrary user files under
        # their own stems. Only trust records from known builders.
        if key not in builders:
            continue
        for field in ("files", "stale_files"):
            for filename in entry.get(field) or []:
                owners.setdefault(filename, key)
    managed = {}
    for path in layer_files(event_dir):
        filename = os.path.basename(path)
        if filename in owners:
            managed[path] = owners[filename]
    return managed


def _missing_members(key: str, stems: set[str]) -> list[str]:
    return [name + DATA_EXT for name, owner in LAYER_ALIASES.items()
            if owner == key and name not in stems]


def _drop_missing_files(event_dir: str, key: str, entry: dict, stale: set[str]) -> None:
    """Reconcile inherited groups against disk."""
    names = entry.get("files", [])
    files = [n for n in names if n not in stale and os.path.isfile(os.path.join(event_dir, n))]
    if "files" in entry:
        entry["files"] = files
    if "stale_files" in entry:
        entry["stale_files"] = [n for n in entry["stale_files"]
                                if os.path.isfile(os.path.join(event_dir, n))]
    if entry["status"] != "ok":
        return
    stems = {os.path.splitext(n)[0] for n in files}
    missing = _missing_members(key, stems)
    if not files and names and not missing:
        missing = names
    if missing:
        retired = [n for n, owner in RETIRED_FILES.items()
                   if owner == key and os.path.isfile(os.path.join(event_dir, n))]
        reason = ("missing on disk: " + ", ".join(missing) if files or not retired else
                  f"older layout ({', '.join(retired)}); rerun with --only {key}")
        entry.update(status="failed", files=[], reason=reason)
        entry.pop("n_frames", None)
        if files:
            entry.setdefault("stale_files", []).extend(files)
            stale.update(files)


def _remove_retired(event_dir: str, summary: dict, rebuilt: set[str]) -> None:
    """Delete retired files once the group that supersedes them was rebuilt in full."""
    for key, entry in summary["layers"].items():
        retired = [n for n in entry.get("stale_files", []) if RETIRED_FILES.get(n) == key]
        if not retired or key not in rebuilt or entry["status"] != "ok":
            continue
        removed = []
        for name in retired:
            try:
                _remove_event_file(event_dir, os.path.join(event_dir, name))
            except OSError as exc:
                log.warning(f"Keeping retired {name} as stale: {exc}")
                continue
            removed.append(name)
        entry["stale_files"] = [n for n in entry["stale_files"] if n not in removed]
        if not entry["stale_files"]:
            del entry["stale_files"]
        if removed:
            summary["notes"].append(
                f"removed {', '.join(removed)}: superseded by the {key} group")


def _probe_gee() -> Optional[str]:
    """Return the last non-interactive readiness failure, or None on success."""
    for attempt in range(LAYER_MAX_ATTEMPTS):
        if attempt:
            time.sleep(2 ** (attempt - 1))
        try:
            if gee_ready(raise_on_error=True):
                return None
            reason = "readiness check returned False"
        except Exception as exc:
            reason = repr(exc)
    return f"Earth Engine probe failed after {LAYER_MAX_ATTEMPTS} attempts: {reason}"


def _remove_event_file(event_dir: str, path: str) -> None:
    """Only unlink direct children. Propagate failures before changing grids."""
    if os.path.dirname(os.path.abspath(path)) != os.path.abspath(event_dir):
        raise ValueError(f"Refusing to remove file outside event directory: {path}")
    os.remove(path)


def process_single_fire(
    event_id: str, args: ProcessingArgs, show_progress: bool = True
) -> dict[str, Any]:
    """Retrieve and harmonize all available layers for ``event_id`` (fail-soft).

    Writes one ``.npz`` per produced layer plus ``coordinates.npz``, ``task_info.npz``,
    and ``task_summary.json`` under ``args.output_dir/<event_id>/``.
    """
    event_dir = os.path.join(args.output_dir, event_id)
    os.makedirs(event_dir, exist_ok=True)
    with _file_lock(event_dir):
        previous = read_summary(event_dir)
        with tempfile.TemporaryDirectory(dir=event_dir, prefix=".build-") as stage:
            return _build_event(event_id, args, show_progress, previous, stage)


def _build_event(event_id: str, args: ProcessingArgs, show_progress: bool,
                 previous: Optional[dict], stage: str) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "event_id": event_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "ok",
        "notes": [],
        "layers": {},
    }
    only = {LAYER_ALIASES.get(k, k) for k in args.only} if args.only else None

    def selected(key: str) -> bool:
        return only is None or key in only

    event_dir = os.path.join(args.output_dir, event_id)
    prev_summary = previous or {}
    prev_layers = prev_summary.get("layers", {})
    interrupted = prev_summary.get("publishing")
    if only and interrupted:
        summary.update(status="error", error="Interrupted publication; rerun without --only")
        return summary

    # --- Resolve the event + processing task (the one fatal step) ---
    try:
        fire_info = get_fire_info(
            event_id,
            firelist_cache=os.path.join(args.cache_dir, FIRELIST_CACHE_NAME),
            cache_dir=args.cache_dir)
        task_info = get_task_info(fire_info, resolution=args.resolution,
                                  buffer=args.buffer, crs=args.crs,
                                  cache_dir=args.cache_dir,
                                  aoi_mode=args.aoi_mode)
    except OutsideHrrrCoverage as exc:
        log.warning(f"[{event_id}] excluded: {exc}")
        summary["status"] = "excluded"
        summary["reason"] = str(exc)
        if previous is None or (only is None and not prev_layers and not interrupted):
            _write_task_summary(args.output_dir, event_id, summary)
        return summary
    except Exception as exc:
        log.error(f"[{event_id}] cannot resolve event: {exc}")
        summary["status"] = "error"
        summary["error"] = str(exc)
        # No layer was touched, so a summary that describes them still holds.
        # Losing it would hide them and take the grid guard from later --only runs.
        keep = prev_layers if only is None else previous is not None
        if not keep and not interrupted:
            _write_task_summary(args.output_dir, event_id, summary)
        return summary

    summary.update({
        "name": task_info.name,
        "year": task_info.year,
        "crs": task_info.crs,
        "resolution_m": task_info.resolution,
        "buffer_m": task_info.buffer,
        "aoi_mode_requested": args.aoi_mode,
        "aoi_mode_effective": task_info.aoi_mode,
        "shape": list(task_info.shape),
        "bounds": list(task_info.bounds),
        "t_start": task_info.t_start.isoformat(),
        "t_end": task_info.t_end.isoformat(),
        "t_end_estimated": task_info.t_end_estimated,
    })
    current_desc = {
        "crs": task_info.crs,
        "shape": list(task_info.shape),
        "bounds": list(task_info.bounds),
        "resolution_m": task_info.resolution,
        "t_start": task_info.t_start.isoformat(),
        "t_end": task_info.t_end.isoformat(),
    }
    disk_desc, disk_ti_exists = _task_descriptor_from_disk(event_dir)
    existing_layers = _managed_layers(event_dir, prev_layers)
    unknown = [k for k in _DESCRIPTOR_KEYS
               if (disk_desc or {}).get(k) is None and prev_summary.get(k) is None]
    clash = _descriptor_clashes(disk_desc or {}, current_desc)
    clash.update(_descriptor_clashes(prev_summary, current_desc))

    if only is not None:
        # A partial run adds layers to an existing directory, so its grid AND
        # time window must match what is already persisted on disk. Refuse
        # rather than mix grids/windows, and leave the existing summary untouched.
        if existing_layers and unknown:
            msg = (
                "existing layer files found but their grid/window cannot be checked: "
                f"neither task_info nor task_summary records {', '.join(unknown)}; "
                "rerun without --only to rebuild cleanly"
            )
            log.error(f"[{event_id}] {msg}")
            summary["status"] = "error"
            summary["error"] = msg
            return summary

        if clash:
            msg = (f"existing outputs are on another grid/window ({clash}) than this run "
                   f"({ {k: current_desc[k] for k in clash} }); rerun without --only, or "
                   f"match the earlier --crs/--resolution/--buffer/--aoi-mode")
            log.error(f"[{event_id}] {msg}")
            summary["status"] = "error"
            summary["error"] = msg
            return summary

    grid_changed = bool(clash or unknown or (disk_ti_exists and disk_desc is None))
    probe = only is None or bool(only & GEE_LAYERS)
    gee_error = _probe_gee() if probe else None
    if gee_error:
        log.warning(f"[{event_id}] {gee_error}")
        if grid_changed and GEE_LAYERS.intersection(existing_layers.values()):
            summary.update(status="error", error=(
                f"{gee_error}; cannot preserve GEE layers on a changed or unknown grid/window"))
            return summary

    if task_info.t_end_estimated:
        summary["notes"].append(
            f"t_end is an estimate (t_start + {DEFAULT_FIRE_WINDOW_DAYS} days): no "
            "FEDS perimeter and no fire-list end date were available.")
    if task_info.aoi_mode != args.aoi_mode:
        summary["notes"].append(
            f"aoi_mode fell back to '{task_info.aoi_mode}' from '{args.aoi_mode}': "
            "this event has no FEDS perimeter geometry, so its lon/lat bounding box "
            "is the only extent available.")

    save_numpy(task_info, DataLayer(name="task_info", data=[asdict(task_info)]),
               stage)
    save_coordinates(task_info, stage)
    log.info(f"[{event_id}] {task_info.name} ({task_info.year}) | "
             f"{task_info.t_start.date()} -> {task_info.t_end.date()} | "
             f"{task_info.resolution} m | {task_info.shape} | {task_info.crs} | "
             f"aoi={task_info.aoi_mode} +{task_info.buffer} m")

    # --- Check remaining optional dependencies ---
    # The GeoPackage is local or known to be absent by now: get_fire_info looked it
    # up first, and raises when the archive is unreachable.
    has_feds = find_event_gpkg(event_id, task_info.year, cache_dir=args.cache_dir) is not None
    summary.update({"has_feds_archive": has_feds,
                    "earth_engine": gee_error is None if probe else prev_summary.get("earth_engine"),
                    "firms_key": _firms_map_key() is not None})

    def record(key: str, status: str, reason: Optional[str] = None,
               layers: Any = None) -> None:
        entry: dict[str, Any] = {"status": status}
        if reason:
            entry["reason"] = reason
        if status == "failed" and key in LAYER_ALIASES.values():
            entry["files"] = []
        layers = _normalize_layers(layers)
        if layers:
            entry["files"] = [f"{layer.name}{DATA_EXT}" for layer in layers]
            if layers[0].timestamps is not None:
                entry["n_frames"] = len(layers[0].data)
        summary["layers"][key] = entry
        if status == "failed":
            log.warning(f"[{event_id}] layer '{key}' FAILED: {reason}")
        elif status == "skipped" and reason and "deselect" not in reason:
            log.warning(f"[{event_id}] layer '{key}' skipped: {reason}")

    def save_and_record(key: str, layers: Any) -> None:
        layers = _normalize_layers(layers)
        missing = _missing_members(key, {layer.name for layer in layers if layer.data})
        if missing:
            record(key, "failed", reason="missing required members: " + ", ".join(missing))
            return
        if not layers or all(len(layer.data) == 0 for layer in layers):
            record(key, "skipped", reason="no data available")
            return
        for layer in layers:
            save_numpy(task_info, layer, stage)
            if key in LAYER_ALIASES.values():
                path = os.path.join(stage, event_id, layer.name + DATA_EXT)
                check = load_numpy(path)
                if check.name != layer.name or len(check.data) != len(layer.data):
                    raise ValueError(f"Failed staged layer verification: {path}")
        if key == "hrrr" and layers[0].note.get("data_gaps"):
            gaps = layers[0].note["data_gaps"]
            write_data_gap_log(task_info, gaps, stage)
            with open(os.path.join(stage, event_id, "data_gaps.json"), encoding="utf-8") as fh:
                if json.load(fh)["gaps"] != gaps:
                    raise ValueError("Failed staged HRRR gap verification")
        record(key, "ok", layers=layers)

    # --- Phase 1: FEDS perimeter (local; feeds masking + fireline_max_frp) ---
    # Keep the uninterpolated observed perimeter (``perimeter_obs``) separate
    # from any interpolated output (``perimeter_out``) so synthetic intermediate
    # frames (which blend future perimeters) never leak into FRP masking.
    perimeter_obs: Optional[DataLayer] = None
    perimeter_out: Optional[DataLayer] = None
    perimeter_axis: Optional[list[datetime]] = None
    perimeter_error: Optional[str] = None
    if has_feds and (selected("burn_perimeter") or selected("fireline_max_frp")
                     or selected("frp_daytime") or selected("frp_nighttime")):
        try:
            perimeter_obs = process_feds25mtbs(task_info, cache_dir=args.cache_dir)
            perimeter_axis = list(perimeter_obs.timestamps or [])
            perimeter_out = (
                interpolate_burn_perimeter(perimeter_obs, multiplier=args.interpolation)
                if args.interpolation > 0 else perimeter_obs
            )
        except Exception as exc:
            perimeter_error = repr(exc)
            perimeter_obs = None
            perimeter_out = None
            if selected("burn_perimeter"):
                record("burn_perimeter", "failed", reason=perimeter_error)
            else:
                summary["notes"].append(
                    f"burn_perimeter failed while building dependent layer(s): {perimeter_error}"
                )
        else:
            if selected("burn_perimeter"):
                save_and_record("burn_perimeter", perimeter_out)
    elif selected("burn_perimeter") and not has_feds:
        record("burn_perimeter", "skipped", reason="event not in FEDS archive")

    # --- Phase 2: independent layers, in parallel, fail-soft ---
    def frp_builder(time_of_day: Literal['all', 'day', 'night']) -> DataLayer:
        if has_feds and perimeter_obs is None:
            raise RuntimeError(
                f"burn_perimeter unavailable for FEDS event: {perimeter_error}"
            )
        return process_frp(task_info,
                           perimeter_data=perimeter_obs if has_feds else None,
                           time_interval_hours=24, time_of_day=time_of_day,
                           cache_dir=args.cache_dir)

    builders: dict[str, Callable[[], Any]] = {
        "fireline": lambda: process_fireline(task_info, cache_dir=args.cache_dir,
                                             timestamps=perimeter_axis),
        "frp_daytime": lambda: frp_builder("day"),
        "frp_nighttime": lambda: frp_builder("night"),
        "elevation": lambda: download_usgs(task_info),
        "landfire": lambda: download_landfire(task_info),
        "building_height": lambda: download_building_height(task_info),
        "landcover": lambda: download_eca(task_info),
        "lai": lambda: download_lai(task_info),
        "sentinel2_rgb": lambda: download_sentinel2_rgb(task_info),
        "terrain_rgb": lambda: download_terrain_rgb(task_info),
        "wui": lambda: download_globalwui(task_info, cache_dir=args.cache_dir),
        "recent_burn": lambda: download_nifc_perimeters(task_info),
        "hrrr": lambda: download_hrrr(task_info, cache_dir=args.cache_dir),
    }

    jobs: list[str] = []
    for key in builders:
        if not selected(key):
            continue
        if key in FEDS_ONLY_LAYERS and not has_feds:
            record(key, "skipped", reason="event not in FEDS archive")
            continue
        if key in GEE_LAYERS and gee_error:
            record(key, "skipped", reason=gee_error)
            continue
        jobs.append(key)

    built: dict[str, list[DataLayer]] = {}

    def run(key: str) -> tuple[str, str, Optional[str], list[DataLayer]]:
        last: Optional[Exception] = None
        for attempt in range(LAYER_MAX_ATTEMPTS):
            try:
                return key, "ok", None, _normalize_layers(builders[key]())
            except LayerUnavailable as exc:
                return key, "skipped", str(exc), []
            except PermissionError as exc:
                return key, "failed", repr(exc), []
            except Exception as exc:
                last = exc
                if attempt + 1 < LAYER_MAX_ATTEMPTS:
                    log.info(f"[{event_id}] '{key}' attempt {attempt + 1} failed "
                             f"({exc}); retrying")
                    time.sleep(2 ** attempt)
        return key, "failed", repr(last), []

    if jobs:
        log.info(f"[{event_id}] retrieving {len(jobs)} layer(s): {sorted(jobs)}")
        with ThreadPoolExecutor(max_workers=max(1, args.layer_workers)) as pool:
            futures = [pool.submit(run, key) for key in jobs]
            for future in tqdm(
                as_completed(futures), total=len(jobs),
                desc=f"[{event_id}] layers", unit=" layer",
                disable=None if show_progress else True, leave=False,
            ):
                key, status, reason, layers = future.result()
                built[key] = layers
                if status == "ok":
                    save_and_record(key, layers)
                    if key == "landfire":
                        for layer in layers:
                            note = layer.note
                            if not note.get("base_pre_fire", note.get("pre_fire", True)):
                                summary["notes"].append(
                                    f"{layer.name}: {note['landfire_version']} is not older "
                                    "than the fire and may already show the burn.")
                            if note.get("filled_from") and not note["pre_fire"]:
                                summary["notes"].append(
                                    f"{layer.name}: {note['filled_fraction']:.3%} filled from "
                                    f"{note['filled_from']}, which is not older than the fire "
                                    "and may already show the burn.")
                else:
                    record(key, status, reason=reason)

    # --- Phase 3: fireline_max_frp (depends on fireline + FRP points) ---
    if selected("fireline_max_frp"):
        if not has_feds:
            record("fireline_max_frp", "skipped", reason="event not in FEDS archive")
        elif perimeter_obs is None:
            record("fireline_max_frp", "failed",
                   reason=f"burn_perimeter unavailable: {perimeter_error}")
        else:
            fireline = next(iter(built.get("fireline") or []), None)
            try:
                if fireline is None:
                    fireline = process_fireline(task_info, cache_dir=args.cache_dir,
                                                timestamps=perimeter_axis)
                # Per-pixel max raw FRP (true MW), not the mass-preserving splat, so
                # the per-segment max stays an observed radiative intensity. One
                # raster per overpass, so night firelines get night FRP.
                frp_points = process_fireline_frp_points(
                    task_info, perimeter_obs,
                    cache_dir=args.cache_dir)
                layer = process_fireline_max_frp(task_info, fireline, frp_points)
                save_and_record("fireline_max_frp", layer)
            except LayerUnavailable as exc:
                record("fireline_max_frp", "skipped", reason=str(exc))
            except Exception as exc:
                record("fireline_max_frp", "failed", reason=repr(exc))

    # Commit only after all builders and staged group readbacks have completed.
    # If interrupted between renames, no file is advertised and --only cannot
    # accidentally adopt a mix of generations on a subsequent run.
    _atomic_write_json(os.path.join(event_dir, SUMMARY_NAME), {
        "event_id": event_id, "status": "error", "layers": {}, "publishing": True,
        "error": "Incomplete publication; rerun without --only",
    })
    if only is None and grid_changed and existing_layers:
        try:
            for path in existing_layers:
                _remove_event_file(event_dir, path)
            gap_path = os.path.join(event_dir, "data_gaps.json")
            if os.path.exists(gap_path):
                _remove_event_file(event_dir, gap_path)
        except (OSError, ValueError) as exc:
            msg = f"Cannot clear previous grid/window: {exc}"
            log.error(f"[{event_id}] {msg}")
            summary.update(status="error", error=msg)
            return summary
        summary["notes"].append(
            f"cleared {len(existing_layers)} stale layer file(s) from prior grid/window"
        )
        existing_layers.clear()
    staged = os.path.join(stage, event_id)
    for name in os.listdir(staged):
        os.replace(os.path.join(staged, name), os.path.join(event_dir, name))
    gap_path = os.path.join(event_dir, "data_gaps.json")
    weather = summary["layers"].get("hrrr", {})
    if (weather.get("status") == "ok" and not built["hrrr"][0].note.get("data_gaps")
            and os.path.exists(gap_path)):
        _remove_event_file(event_dir, gap_path)

    # --- Finalize ---
    def counts(keys) -> dict[str, int]:
        return {s: sum(summary["layers"][key]["status"] == s for key in keys)
                for s in ("ok", "skipped", "failed")}

    requested = set(summary["layers"])
    if only is not None:
        # Carry forward unrequested groups. Only save_and_record can declare
        # a file current for a requested group, even on partial success.
        summary["layers"] = {**prev_layers, **summary["layers"]}
        # A group that already lists its files is complete: any other file of it is a
        # leftover, whatever put it there.
        listed = {key for key, entry in summary["layers"].items()
                  if entry.get("files") is not None or entry.get("stale_files") is not None}
        for path, key in existing_layers.items():
            fname = os.path.basename(path)
            entry = summary["layers"].setdefault(key, {"status": "ok"})
            files, stale_files = entry.get("files") or [], entry.get("stale_files") or []
            if fname in files or fname in stale_files:
                continue
            if selected(key) or key in listed or entry.get("status") != "ok":
                entry["stale_files"] = stale_files + [fname]
            else:
                entry["files"] = files + [fname]
                try:
                    layer = load_numpy(path)
                    if layer.timestamps is not None:
                        entry["n_frames"] = len(layer.data)
                except Exception:  # unreadable file: still list it, without a count
                    pass
        stale = {n for entry in summary["layers"].values() for n in entry.get("stale_files", [])}
        for key, entry in summary["layers"].items():
            _drop_missing_files(event_dir, key, entry, stale)
        # A failed group may have just invalidated a sibling listed elsewhere.
        for entry in summary["layers"].values():
            if "files" in entry:
                entry["files"] = [n for n in entry["files"] if n not in stale]
        _remove_retired(event_dir, summary, requested)
    else:
        ok_files = {
            f for v in summary["layers"].values() if v.get("status") == "ok"
            for f in v.get("files", [])
        }
        removed_stale = []
        for path, owner in existing_layers.items():
            fname = os.path.basename(path)
            if gee_error and owner in GEE_LAYERS:
                summary["layers"][owner].setdefault("stale_files", []).append(fname)
            elif fname not in ok_files:
                _remove_event_file(event_dir, path)
                removed_stale.append(fname)
        if removed_stale:
            summary["notes"].append(
                f"removed stale layer file(s) not produced in this run: "
                f"{', '.join(sorted(removed_stale))}"
            )
        gap_path = os.path.join(event_dir, "data_gaps.json")
        if (summary["layers"].get("hrrr", {}).get("status") != "ok"
                and os.path.exists(gap_path)):
            _remove_event_file(event_dir, gap_path)

    summary["run_counts"] = counts(requested)
    summary["counts"] = counts(summary["layers"])
    if summary["counts"]["failed"]:
        summary["status"] = "partial"
    path = _write_task_summary(args.output_dir, event_id, summary)
    log.info(f"[{event_id}] done: {summary['counts']['ok']} ok, "
             f"{summary['counts']['skipped']} skipped, "
             f"{summary['counts']['failed']} failed -> {path}")
    return summary


forge_event = process_single_fire


def parse_batch_input(batch_input: str) -> list[str]:
    """Parse batch input which can be a file path or comma-separated event IDs.
    
    Args:
        batch_input: Either a path to a file containing event IDs (one per line)
                     or a comma-separated string of event IDs.
    
    Returns:
        List of event IDs to process.
    """
    if os.path.isfile(batch_input):
        log.info(f"Reading event IDs from file: {batch_input}")
        with open(batch_input, 'r') as f:
            event_ids = [line.strip() for line in f if line.strip() and not line.startswith('#')]
        log.info(f"Found {len(event_ids)} event IDs in file")
        return event_ids
    
    event_ids = [eid.strip() for eid in batch_input.split(',') if eid.strip()]
    log.info(f"Parsed {len(event_ids)} event IDs from input")
    return event_ids


def process_batch(
    event_ids: list[str],
    args: ProcessingArgs,
    max_workers: int = 2,
) -> dict[str, dict[str, Any]]:
    """Process multiple fire events concurrently, each independent and fail-soft.

    Events share the in-process FIRMS/firepix caches. A failure in one event never
    affects the others. Writes a ``batch_summary.json`` aggregating each event's
    per-layer outcome.

    Args:
        event_ids: Event IDs to process.
        args: Processing configuration (each event also parallelizes its layers,
            so keep ``max_workers`` moderate, e.g. 1-4).
        max_workers: Number of events processed in parallel.

    Returns:
        Mapping of event ID to its task-summary dict.
    """
    if max_workers <= 0:
        raise ValueError(f"max_workers must be positive, got {max_workers}")
    # Deduplicate while preserving order so two workers never write the same
    # event directory concurrently.
    event_ids = list(dict.fromkeys(event_ids))
    log.info(f"Batch: {len(event_ids)} event(s) across {max_workers} worker(s)")
    all_results: dict[str, dict[str, Any]] = {}

    def worker(event_id: str) -> tuple[str, dict[str, Any]]:
        try:
            # Per-event layer bars would collide with the outer events bar below,
            # so suppress them; this bar tracks whole-event progress instead.
            return event_id, process_single_fire(event_id, args, show_progress=False)
        except Exception as exc:  # defensive: process_single_fire is already fail-soft
            log.error(f"[{event_id}] fatal error: {exc}")
            return event_id, {"event_id": event_id, "status": "error", "error": str(exc)}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker, eid) for eid in event_ids]
        for future in tqdm(as_completed(futures), total=len(event_ids), desc="events"):
            event_id, result = future.result()
            all_results[event_id] = result

    tally = {"ok": 0, "partial": 0, "error": 0, "excluded": 0}
    for result in all_results.values():
        tally[result.get("status", "ok") if result.get("status") in tally else "ok"] += 1

    summary = {
        "total": len(event_ids),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **tally,
        "events": {
            eid: {
                "status": r.get("status"),
                "counts": r.get("counts"),
                "run_counts": r.get("run_counts"),
                "layers": {k: v.get("status")
                           for k, v in (r.get("layers") or {}).items()},
            }
            for eid, r in all_results.items()
        },
    }
    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, "batch_summary.json")
    _atomic_write_json(summary_path, summary)

    log.info("=" * 60)
    log.info(f"Batch complete: {tally['ok']} ok, {tally['partial']} partial, "
             f"{tally['error']} error, {tally['excluded']} excluded -> {summary_path}")
    log.info("=" * 60)
    return all_results


# User-facing layer names accepted by ``--only`` (output file stems). Builder
# keys that emit multiple layers are expanded to those names; ``landfire`` and
# ``hrrr`` also remain valid via LAYER_ALIASES.
AVAILABLE_LAYERS = [
    "burn_perimeter", "fireline", "fireline_max_frp", "frp_daytime", "frp_nighttime",
    "elevation", "terrain_rgb", "canopy_bulk_density", "canopy_cover", "recent_burn",
    "building_height", "landcover", *LAI_LAYERS, "sentinel2_rgb", "wui", "r2", "u10", "v10",
]
