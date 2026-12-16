"""Load FireDataForge outputs straight into an ML pipeline.

Because every layer is harmonized onto one grid, an event's static rasters stack into
a single ``(C, H, W)`` array -- exactly the shape a CNN wants. This walks through the
stacking, then wraps it in a tiny PyTorch ``Dataset``.

Open it as a notebook (the ``# %%`` cells) or just run it:

    python examples/ml_dataloader.py [output]
"""

# %% Setup -- make `import firedataforge` work when run from anywhere in the repo.
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import firedataforge as fdf
from firedataforge.io import current_files, event_reader, read_summary

# The stacking is pure NumPy; only the Dataset at the end needs torch.
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch, Dataset = None, object

# Static, single-frame task-grid layers with a fixed channel order across events.
# (Coarser ~500 m HRRR weather layers sit on a different grid and should be
# loaded separately or resampled explicitly.) For LAI comparisons pass e.g.
# channels=[..., "lai_tc"] or "lai_peak"; "lai_prefire_source" is a QC channel.
CHANNELS = ["elevation", "canopy_bulk_density", "canopy_cover", "building_height",
            "landcover", "lai_prefire"]


def _load_layer(path):
    """The layer stored at ``path``, or ``None`` when it is absent or unreadable."""
    if not os.path.exists(path):
        return None
    try:
        return fdf.load_numpy(path)
    except Exception as exc:  # a damaged file can fail anywhere in zip, zlib, numpy or json
        print(f"warning: ignoring unreadable {path} ({exc!r})", file=sys.stderr)
        return None


def _task_grid_shape(event_dir):
    """Return the event's primary ``(H, W)`` grid shape from coordinates/task_info."""
    coords = _load_layer(os.path.join(event_dir, f"coordinates{fdf.DATA_EXT}"))
    if coords is not None and coords.georeference is not None:
        return tuple(coords.georeference.shape)
    ti = _load_layer(os.path.join(event_dir, f"task_info{fdf.DATA_EXT}"))
    if ti is not None and ti.data and isinstance(ti.data[0], dict) and "shape" in ti.data[0]:
        return tuple(ti.data[0]["shape"])
    return None


def _is_valid_event_dir(event_dir, channels=CHANNELS):
    """True if ``event_dir`` is a non-excluded event that :func:`load_event_stack` can load."""
    summary = read_summary(event_dir)
    if summary and summary.get("status") in ("excluded", "error"):
        return False
    try:
        load_event_stack(event_dir, channels=channels)
        return True
    except FileNotFoundError:
        return False


# %% Stack one event's static layers into a fixed-order (C, H, W) tensor + availability mask.
@event_reader
def load_event_stack(event_dir, channels=CHANNELS):
    """Stack ``channels`` onto the event's task grid in fixed channel order.

    Every event produces the exact same channel count and ordering: missing,
    unreadable, failed/stale (per ``task_summary.json``), or non-task-grid layers are filled
    with ``NaN`` and flagged ``False`` in the returned boolean ``present`` mask
    so downstream batches never shift channel identities.
    """
    current = current_files(event_dir)
    shape = _task_grid_shape(event_dir)
    if shape is None:
        raise FileNotFoundError(f"no grid descriptors (coordinates/task_info) in {event_dir}")

    arrays = []
    present = []
    for name in channels:
        path = os.path.join(event_dir, f"{name}{fdf.DATA_EXT}")
        if current is not None and os.path.basename(path) not in current:
            arrays.append(np.full(shape, np.nan, dtype=np.float32))
            present.append(False)
            continue
        layer = _load_layer(path)
        if layer is not None and layer.data:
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


# %% Wrap it as a PyTorch Dataset.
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


# %% Try it on the first valid event we can find.
if __name__ == "__main__":
    OUTPUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "output"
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


# %% Pull a sample through the Dataset.
if __name__ == "__main__":
    if torch is None:
        print("\ninstall torch to run the Dataset part: pip install torch")
        raise SystemExit(0)

    dataset = FireEventDataset(OUTPUT_DIR)
    features, mask, event_id = dataset[0]
    print(f"\nDataset of {len(dataset)} event(s)")
    print(f"sample 0   : {tuple(features.shape)} {features.dtype} tensor for event {event_id} "
          f"({int(mask.sum())}/{len(mask)} channels present)")
    # To batch across events, crop them to a common (H, W) first -- grids differ per fire.
