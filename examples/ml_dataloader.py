"""Load FireDataForge outputs straight into an ML pipeline.

Because every layer is harmonized onto one grid, an event's static rasters stack into
a single ``(C, H, W)`` array -- exactly the shape a CNN wants. This walks through the
stacking, then wraps it in a tiny PyTorch ``Dataset``.

Open it as a notebook (the ``# %%`` cells) or just run it:

    python examples/ml_dataloader.py [output]
"""

# %% Setup -- make `import firedataforge` work when run from anywhere in the repo.
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import firedataforge as fdf

OUTPUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "output"

# Static, single-frame task-grid layers with a fixed channel order across events.
# (Coarser ~500 m HRRR weather layers sit on a different grid and should be
# loaded separately or resampled explicitly.)
CHANNELS = ["elevation", "canopy_bulk_density", "canopy_cover", "building_height",
            "landcover", "lai"]


def _task_grid_shape(event_dir):
    """Return the event's primary ``(H, W)`` grid shape from coordinates/task_info."""
    coords_path = fdf.resolve_path(os.path.join(event_dir, f"coordinates{fdf.DATA_EXT}"))
    if os.path.exists(coords_path):
        georef = fdf.load_numpy(coords_path).georeference
        if georef is not None:
            return tuple(georef.shape)
    ti_path = fdf.resolve_path(os.path.join(event_dir, f"task_info{fdf.DATA_EXT}"))
    if os.path.exists(ti_path):
        ti = fdf.load_numpy(ti_path)
        if ti.data and isinstance(ti.data[0], dict) and "shape" in ti.data[0]:
            return tuple(ti.data[0]["shape"])
    return None


from firedataforge.pipeline import LAYER_ALIASES


def _read_summary(event_dir):
    """Return parsed ``task_summary.json`` dict if present, else ``None``."""
    summ_path = os.path.join(event_dir, "task_summary.json")
    if not os.path.isfile(summ_path):
        return None
    try:
        with open(summ_path) as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _channel_is_valid_in_summary(name, summary, filename=None):
    """False when ``task_summary.json`` marks the resolved file failed/skipped/stale."""
    if not summary:
        return True
    layers = summary.get("layers")
    if not isinstance(layers, dict):
        return True
    key = LAYER_ALIASES.get(name, name)
    entry = layers.get(key)
    if not isinstance(entry, dict):
        return True
    if entry.get("status") != "ok":
        return False
    files = entry.get("files") or []
    stale = entry.get("stale_files") or []
    if filename is not None:
        if filename in files:
            return True
        return filename not in stale
    if f"{name}{fdf.DATA_EXT}" in files or f"{name}.npy" in files:
        return True
    return f"{name}{fdf.DATA_EXT}" not in stale and f"{name}.npy" not in stale


def _is_valid_event_dir(event_dir, channels=CHANNELS):
    """True if ``event_dir`` is a non-excluded event that :func:`load_event_stack` can load."""
    summary = _read_summary(event_dir)
    if summary and summary.get("status") in ("excluded", "error"):
        return False
    try:
        load_event_stack(event_dir, channels=channels)
        return True
    except FileNotFoundError:
        return False


# %% Stack one event's static layers into a fixed-order (C, H, W) tensor + availability mask.
def load_event_stack(event_dir, channels=CHANNELS):
    """Stack ``channels`` onto the event's task grid in fixed channel order.

    Every event produces the exact same channel count and ordering: missing,
    failed/stale (per ``task_summary.json``), or non-task-grid layers are filled
    with ``NaN`` and flagged ``False`` in the returned boolean ``present`` mask
    so downstream batches never shift channel identities.
    """
    shape = _task_grid_shape(event_dir)
    if shape is None:
        raise FileNotFoundError(f"no grid descriptors (coordinates/task_info) in {event_dir}")
    summary = _read_summary(event_dir)

    arrays = []
    present = []
    for name in channels:
        path = fdf.resolve_path(os.path.join(event_dir, f"{name}{fdf.DATA_EXT}"))
        if not _channel_is_valid_in_summary(name, summary, os.path.basename(path)):
            arrays.append(np.full(shape, np.nan, dtype=np.float32))
            present.append(False)
            continue
        if os.path.exists(path):
            layer = fdf.load_numpy(path)
            if layer.data:
                frame = np.asarray(layer.data[0], np.float32)
                if frame.ndim == 2 and frame.shape == shape:
                    arrays.append(frame)
                    present.append(True)
                    continue
        arrays.append(np.full(shape, np.nan, dtype=np.float32))
        present.append(False)

    if not any(present):
        raise FileNotFoundError(f"no stackable layers in {event_dir}")
    return np.stack(arrays), list(channels), np.array(present, dtype=bool)


# %% Try it on the first valid event we can find.
if not os.path.isdir(OUTPUT_DIR):
    raise SystemExit(f"Output directory not found: {OUTPUT_DIR}")

events = sorted(
    d for d in os.listdir(OUTPUT_DIR)
    if os.path.isdir(os.path.join(OUTPUT_DIR, d))
    and _is_valid_event_dir(os.path.join(OUTPUT_DIR, d))
)
print(f"{len(events)} valid event(s) under {OUTPUT_DIR}/: {events}")
if not events:
    raise SystemExit(f"No valid event directories with raster layers found under {OUTPUT_DIR}/")

stack, names, present = load_event_stack(os.path.join(OUTPUT_DIR, events[0]))
print(f"\nevent      : {events[0]}")
print(f"stacked    : {stack.shape}  (C, H, W)")
print(f"channels   : {[n for n, ok in zip(names, present) if ok]} (present {int(present.sum())}/{len(names)})")
print(f"value range: {np.nanmin(stack):.2f} .. {np.nanmax(stack):.2f}")


# %% Wrap it as a PyTorch Dataset and pull a sample.
# Everything above is pure NumPy; torch is only needed here, so import it lazily.
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    print("\ninstall torch to run the Dataset part: pip install torch")
    raise SystemExit(0)


class FireEventDataset(Dataset):
    """Yields ``(features, present_mask, event_id)`` for every valid event under ``output_dir``."""

    def __init__(self, output_dir, channels=CHANNELS):
        self.channels = list(channels)
        self.dirs = [
            os.path.join(output_dir, e) for e in sorted(os.listdir(output_dir))
            if os.path.isdir(os.path.join(output_dir, e))
            and _is_valid_event_dir(os.path.join(output_dir, e), self.channels)
        ]

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, idx):
        features, _, mask = load_event_stack(self.dirs[idx], self.channels)
        return (
            torch.from_numpy(features),
            torch.from_numpy(mask),
            os.path.basename(self.dirs[idx]),
        )


dataset = FireEventDataset(OUTPUT_DIR)
features, mask, event_id = dataset[0]
print(f"\nDataset of {len(dataset)} event(s)")
print(f"sample 0   : {tuple(features.shape)} {features.dtype} tensor for event {event_id} "
      f"({int(mask.sum())}/{len(mask)} channels present)")
# To batch across events, crop them to a common (H, W) first -- grids differ per fire.
