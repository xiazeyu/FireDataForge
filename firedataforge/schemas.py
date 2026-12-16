"""Stdlib-only data contract for FireDataForge layers and tasks."""

import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

# 1.0/1.1 (0.1): initial / aoi_wkt; 2.0 (0.2): .npz; 3.0 (0.3): UTC, pre-fire fuels/S2, avg FRP, AK.
# 0.3.1 adds the LAI group without changing the container format.
SCHEMA_VERSION = "3.0"


@dataclass
class FireEvent:
    """Wildfire metadata keyed by MTBS Event ID."""
    event_id: str
    name: str
    year: int
    acres_burned: int
    t_start: datetime
    t_end: datetime
    bounds: tuple[float, float, float, float]
    crs: str = "EPSG:4326"
    aoi_wkt: Optional[str] = None
    t_end_estimated: bool = False  # t_end is a guessed window, not an observation


@dataclass
class ProcessingTask:
    """Spatial grid, CRS, and active time window for processing one fire event."""
    event_id: str
    name: str
    year: int
    t_start: datetime
    t_end: datetime
    resolution: int
    bounds: tuple[float, float, float, float]
    shape: tuple[int, int]
    crs: str
    t_end_estimated: bool = False
    buffer: int = 100
    aoi_mode: str = "bbox"

    @property
    def ignition(self) -> datetime:
        """Earlier of MTBS ID date suffix (``YYYYMMDD``) and ``t_start`` (cutoff for pre-fire layers)."""
        try:
            ignition = datetime.strptime(self.event_id[-8:], "%Y%m%d")
        except ValueError:
            return self.t_start
        return min(ignition, self.t_start)

    @property
    def prefire_cutoff(self) -> datetime:
        """00:00 UTC of the ignition day: exclusive upper bound for pre-fire imagery."""
        ignition = self.ignition
        return datetime(ignition.year, ignition.month, ignition.day)


@dataclass
class GeoReference:
    """Self-contained georeferencing for the shared task grid (stored in ``coordinates.npz``).

    HRRR weather layers share ``bounds``/``crs`` on a coarser grid; derive their grid
    from ``bounds`` and array shape rather than ``shape``/``transform`` here.
    """
    crs: str
    bounds: tuple[float, float, float, float]
    shape: tuple[int, int]
    resolution: int
    transform: tuple[float, float, float, float, float, float]
    crs_wkt: Optional[str] = None
    crs_proj4: Optional[str] = None
    crs_epsg: Optional[int] = None


@dataclass
class DataLayer:
    """Envelope for one persisted layer (frames in ``data``, parallel UTC ``timestamps``, metadata)."""
    name: str
    data: list[Any]
    version: str = SCHEMA_VERSION
    timestamps: Optional[list[datetime]] = None
    source: Optional[str] = None
    native_resolution: Optional[int] = None
    current_resolution: Optional[int] = None
    unit: Optional[str] = None
    categories: Optional[dict[int, str]] = None
    georeference: Optional[GeoReference] = None
    note: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.timestamps is not None and len(self.timestamps) != len(self.data):
            raise ValueError(
                f"DataLayer('{self.name}'): timestamps and data must be "
                f"parallel, got {len(self.timestamps)} timestamps for "
                f"{len(self.data)} data frame(s)."
            )


@dataclass
class ProcessingArgs:
    """Configuration for single-event and batch pipeline runs."""
    resolution: int = 30
    buffer: int = 600
    aoi_mode: str = "tight"
    crs: Optional[str] = None
    output_dir: str = "output"
    interpolation: int = 0
    cache_dir: str = field(
        default_factory=lambda: os.environ.get("FIREDATAFORGE_CACHE", "cache")
    )
    verbose: bool = False
    only: Optional[list[str]] = None
    layer_workers: int = 5

    def __post_init__(self) -> None:
        if self.resolution <= 0:
            raise ValueError(f"resolution must be positive, got {self.resolution}")
        if self.buffer < 0:
            raise ValueError(f"buffer must be non-negative, got {self.buffer}")
        if self.interpolation < 0:
            raise ValueError(
                f"interpolation must be non-negative, got {self.interpolation}"
            )
        if self.layer_workers <= 0:
            raise ValueError(
                f"layer_workers must be positive, got {self.layer_workers}"
            )
