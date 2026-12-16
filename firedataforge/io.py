"""Pickle-free ``.npz`` layer persistence and grid coordinate writer.

Each file stores ``meta`` (tagged JSON) plus either stacked ``data`` ``(T, ...)``
or ragged ``data_000``..``data_NNN`` arrays.
"""

import errno
import json
import logging
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, fields, replace
from datetime import datetime
from functools import wraps
from typing import Any, Optional

import numpy as np

from firedataforge.constants import RETIRED_FILES, _apply_default_mode
from firedataforge.schemas import DataLayer, GeoReference, ProcessingTask

log = logging.getLogger(__name__)

DATA_EXT = ".npz"
SUMMARY_NAME = "task_summary.json"
NON_RASTER_LAYERS = ("task_info", "coordinates")
_TYPE_KEY = "__fdf_type__"  # tagged-JSON marker


def _encode(obj: Any) -> Any:
    """Convert ``obj`` into JSON-serializable form, tagging non-JSON types."""
    if isinstance(obj, datetime):
        return {_TYPE_KEY: "datetime", "value": obj.isoformat()}
    if isinstance(obj, np.ndarray):
        return {_TYPE_KEY: "ndarray", "dtype": obj.dtype.str,
                "shape": list(obj.shape), "value": obj.tolist()}
    if isinstance(obj, np.generic):
        return _encode(obj.item())
    if isinstance(obj, tuple):
        return {_TYPE_KEY: "tuple", "value": [_encode(v) for v in obj]}
    if isinstance(obj, dict):
        # JSON object keys are always strings; a dict keyed by anything else
        # (``categories`` is keyed by int) is encoded as an item list instead.
        if all(isinstance(k, str) for k in obj):
            return {k: _encode(v) for k, v in obj.items()}
        return {_TYPE_KEY: "dict",
                "items": [[_encode(k), _encode(v)] for k, v in obj.items()]}
    if isinstance(obj, list):
        return [_encode(v) for v in obj]
    return obj


def _decode(obj: Any) -> Any:
    """Inverse of :func:`_encode`."""
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    if isinstance(obj, dict):
        kind = obj.get(_TYPE_KEY)
        if kind == "datetime":
            return datetime.fromisoformat(obj["value"])
        if kind == "tuple":
            return tuple(_decode(v) for v in obj["value"])
        if kind == "ndarray":
            return np.asarray(obj["value"],
                              dtype=np.dtype(obj["dtype"])).reshape(obj["shape"])
        if kind == "dict":
            return {_decode(k): _decode(v) for k, v in obj["items"]}
        return {k: _decode(v) for k, v in obj.items()}
    return obj


def _pack_frames(frames: list[Any]) -> tuple[dict[str, np.ndarray], str]:
    """Split a ``DataLayer.data`` list into ``.npz`` arrays plus a layout tag."""
    if frames and all(isinstance(f, np.ndarray) for f in frames):
        first = frames[0]
        if all(f.shape == first.shape and f.dtype == first.dtype for f in frames):
            return {"data": np.stack(frames)}, "stacked"
        return {f"data_{i:03d}": f for i, f in enumerate(frames)}, "ragged"
    # Non-array payloads (e.g. task_info's config dict) ride along in the JSON.
    return {}, "json"


def _write_layer(path: str, layer: DataLayer) -> None:
    """Write ``layer`` to ``path`` as a compressed, pickle-free ``.npz``."""
    if any(isinstance(f, np.ndarray) and f.dtype.hasobject for f in layer.data):
        # numpy would pickle these, and load_numpy refuses pickles.
        raise TypeError(f"Layer '{layer.name}' holds object-dtype data, which cannot be saved")

    # Build the metadata dict field-by-field rather than via asdict(), which
    # would deep-copy every frame just to have it thrown away by _pack_frames.
    meta = {f.name: getattr(layer, f.name) for f in fields(layer) if f.name != "data"}
    if layer.georeference is not None:
        meta["georeference"] = asdict(layer.georeference)

    arrays, layout = _pack_frames(layer.data)
    meta["layout"] = layout
    meta["n_frames"] = len(layer.data)
    if layout == "json":
        meta["data"] = layer.data

    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=parent, prefix=f".{os.path.basename(path)}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(
                fh, meta=np.array(json.dumps(_encode(meta))), **arrays
            )
        _apply_default_mode(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _atomic_write_json(path: str, payload: dict) -> str:
    """Write ``payload`` as indented JSON atomically via unique tmp + replace."""
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=f".{os.path.basename(path)}.", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
        _apply_default_mode(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


@contextmanager
def _file_lock(path: str, *, shared: bool = False, create: bool = False):
    """Lock an event directory or cache lock file where supported."""
    try:
        import fcntl
    except ImportError:
        log.warning("fcntl unavailable, proceeding without a process lock on %s", path)
        yield
        return

    flags = (os.O_CREAT | os.O_RDWR) if create else os.O_RDONLY
    fd = None
    try:
        fd = os.open(path, flags, 0o600)
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
    except OSError as exc:
        if fd is not None:
            os.close(fd)
        if not isinstance(exc, PermissionError) and exc.errno not in (
            errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS,
            errno.EBADF, errno.EINVAL, errno.EROFS, errno.EACCES, errno.EPERM,
        ):
            raise
        log.warning("Proceeding without a process lock on %s: %s", path, exc)
        yield
        return

    try:
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError as exc:
            log.warning("Could not unlock %s: %s", path, exc)
        finally:
            os.close(fd)


def event_read_lock(event_dir: str):
    """Hold across summary lookup and all layer reads for a coherent event snapshot."""
    return _file_lock(event_dir, shared=True)


def event_reader(func):
    """Hold the event read lock from summary lookup through the last layer read."""
    @wraps(func)
    def locked(event_dir, *args, **kwargs):
        with event_read_lock(event_dir):
            return func(event_dir, *args, **kwargs)
    return locked


def _summary_layers(summary: Any, path: str = SUMMARY_NAME) -> Optional[dict[str, dict]]:
    """Validate before any consumer iterates, repairs or rewrites the manifest."""
    if summary is None:
        return None
    if not isinstance(summary, dict):
        raise ValueError(f"{path}: root must be an object")
    if summary.get("status") not in ("ok", "partial", "excluded", "error"):
        raise ValueError(f"{path}: missing or invalid status")
    layers = summary.get("layers")
    if not isinstance(layers, dict):
        raise ValueError(f"{path}: layers must be an object")
    for key, entry in layers.items():
        field = f"{path}: layers.{key}"
        if not isinstance(entry, dict):
            raise ValueError(f"{field} must be an object")
        if entry.get("status") not in ("ok", "skipped", "failed"):
            raise ValueError(f"{field}.status missing or invalid")
        for name in ("files", "stale_files"):
            names = entry.get(name, [])
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                raise ValueError(f"{field}.{name} must be a list of strings")
    return layers


def _load_summary(event_dir: str) -> Optional[dict]:
    """Return None only if the summary is absent."""
    path = os.path.join(event_dir, SUMMARY_NAME)
    try:
        with open(path, encoding="utf-8") as fh:
            summary = json.load(fh)
    except (OSError, ValueError) as exc:
        if isinstance(exc, FileNotFoundError) and not os.path.lexists(path):
            return None
        raise ValueError(f"{path}: cannot read JSON root ({exc})") from exc
    if summary is None:
        raise ValueError(f"{path}: root must be an object")
    _summary_layers(summary, path)
    return summary


def read_summary(event_dir: str) -> Optional[dict]:
    """Validate the summary and exclude stale and retired files from every active list."""
    summary = _load_summary(event_dir)
    if summary is not None:
        entries = summary["layers"].values()
        stale = {n for entry in entries for n in entry.get("stale_files", [])}
        stale.update(RETIRED_FILES)
        for entry in entries:
            if "files" in entry:
                entry["files"] = [n for n in entry["files"]
                                  if n.endswith(DATA_EXT) and n not in stale]
    return summary


def current_files(event_dir: str) -> Optional[set[str]]:
    """Active layer filenames, or None if there is no summary."""
    summary = read_summary(event_dir)
    if summary is None:
        return None
    return {n for entry in summary["layers"].values() if entry["status"] == "ok"
            for n in entry.get("files", [])}


def save_numpy(
    task_info: ProcessingTask,
    data: DataLayer,
    output_dir: str = 'output'
) -> None:
    """Save a processed layer to a compressed ``.npz``.

    Creates a directory structure: ``output_dir/event_id/data_name.npz``

    Args:
        task_info: Task configuration containing event_id.
        data: Data to save with metadata.
        output_dir: Base output directory.
    """
    event_id = task_info.event_id
    output_path = os.path.join(output_dir, event_id)
    os.makedirs(output_path, exist_ok=True)

    output_path = os.path.join(output_path, f"{data.name}{DATA_EXT}")
    # Default current_resolution to the task grid; coarser layers (e.g. HRRR) set it explicitly.
    if data.current_resolution is None:
        data = replace(data, current_resolution=task_info.resolution)

    _write_layer(output_path, data)

    log.info(f"Saved {data.name} data to {output_path}")


def layer_files(event_dir: str, include_non_raster: bool = False) -> list[str]:
    """List sorted .npz paths, optionally including task_info and coordinates."""
    try:
        entries = os.scandir(event_dir)
    except FileNotFoundError:
        return []
    with entries:
        return sorted(
            entry.path for entry in entries
            if entry.name.endswith(DATA_EXT) and entry.is_file(follow_symlinks=False)
            and (include_non_raster or os.path.splitext(entry.name)[0] not in NON_RASTER_LAYERS)
        )


def load_numpy(filepath: str) -> DataLayer:
    """Load a pickle-free .npz layer."""
    with np.load(filepath, allow_pickle=False) as handle:
        meta = _decode(json.loads(handle["meta"].item()))
        layout = meta.pop("layout", "stacked")
        n_frames = meta.pop("n_frames", None)
        if layout == "stacked":
            # Unstack to per-frame views for DataLayer.data.
            meta["data"] = list(handle["data"])
        elif layout == "ragged":
            keys = sorted(
                (k for k in handle.files if k.startswith("data_")),
                key=lambda k: int(k.split("_", 1)[1]),
            )
            if n_frames is not None and len(keys) != int(n_frames):
                raise ValueError(
                    f"Corrupt ragged layer {filepath}: expected {n_frames} frame(s), "
                    f"found {len(keys)}"
                )
            meta["data"] = [handle[k] for k in keys]
        elif "data" not in meta:
            meta["data"] = []

    geo = meta.get("georeference")
    if isinstance(geo, dict):
        meta["georeference"] = GeoReference(**geo)
    return DataLayer(**meta)


def save_coordinates(
    task_info: ProcessingTask,
    output_dir: str = 'output'
) -> None:
    """Save 1-D pixel-center coordinates ``[x, y]`` (top-to-bottom y) and ``GeoReference``."""
    minx, miny, maxx, maxy = task_info.bounds
    height, width = task_info.shape

    px = (maxx - minx) / width if width else 0.0
    py = (maxy - miny) / height if height else 0.0

    x = minx + (np.arange(width) + 0.5) * px
    y = maxy - (np.arange(height) + 0.5) * py

    transform = (px, 0.0, minx, 0.0, -py, maxy)

    # Embed self-contained CRS info (WKT/PROJ4/EPSG) for offline/archival reads.
    try:
        from pyproj import CRS as _CRS
        _crs_obj = _CRS.from_user_input(task_info.crs)
        crs_wkt = _crs_obj.to_wkt()
        crs_proj4 = _crs_obj.to_proj4()
        crs_epsg = _crs_obj.to_epsg()
    except Exception:  # pragma: no cover - defensive only
        crs_wkt = None
        crs_proj4 = None
        crs_epsg = None

    coords = DataLayer(
        name="coordinates",
        data=[x, y],
        timestamps=None,
        source="Derived from ProcessingTask grid",
        native_resolution=task_info.resolution,
        unit="CRS units",
        georeference=GeoReference(
            crs=task_info.crs,
            bounds=task_info.bounds,
            shape=task_info.shape,
            resolution=task_info.resolution,
            transform=transform,
            crs_wkt=crs_wkt,
            crs_proj4=crs_proj4,
            crs_epsg=crs_epsg,
        ),
        note={"axes": ["x (width)", "y (height, top-to-bottom)"]},
    )

    save_numpy(task_info, coords, output_dir)
