from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol, runtime_checkable
import numpy as np

@dataclass(frozen=True, slots=True)
class AcquisitionAxis:
    """Dates in source order; network indices are always zero-based."""
    dates: np.ndarray
    def __post_init__(self):
        dates = np.array(self.dates, dtype="datetime64[D]", copy=True)
        if dates.ndim != 1 or not dates.size or np.isnat(dates).any():
            raise ValueError("dates must be a nonempty 1-D valid date axis")
        if np.unique(dates).size != dates.size:
            raise ValueError("duplicate acquisitions")
        dates.setflags(write=False)
        object.__setattr__(self, "dates", dates)

@dataclass(frozen=True, slots=True)
class InterferogramNetwork:
    """Directed acquisition pairs [master, slave]; preserves input order.

    The orientation alone does not specify the physical phase sign.
    """
    acquisitions: AcquisitionAxis
    pairs: np.ndarray
    def __post_init__(self):
        raw = np.asarray(self.pairs)
        if raw.ndim != 2 or raw.shape[1] != 2 or raw.dtype.kind not in "iu":
            raise ValueError("pairs must be an integer array of shape (n_ifg, 2)")
        if raw.size and (raw.min() < 0 or raw.max() >= len(self.acquisitions.dates)):
            raise ValueError("acquisition index out of bounds")
        pairs = np.array(raw, dtype=np.int64, copy=True)
        if np.any(pairs[:,0] == pairs[:,1]):
            raise ValueError("self interferogram")
        pairs.setflags(write=False)
        object.__setattr__(self, "pairs", pairs)

    @property
    def temporal_baseline_days(self) -> np.ndarray:
        d = self.acquisitions.dates
        return (d[self.pairs[:,1]] - d[self.pairs[:,0]]).astype(np.int64)

@dataclass(frozen=True, slots=True)
class RasterWindow:
    """Zero-based radar coordinates: x=range, y=azimuth."""
    x: int
    y: int
    width: int
    height: int
    def __post_init__(self):
        if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) for v in (self.x,self.y,self.width,self.height)):
            raise TypeError("window coordinates must be integers")
        if min(self.x,self.y)<0 or min(self.width,self.height)<=0:
            raise ValueError("invalid raster window")

    def validate(self, shape: tuple[int,int]) -> None:
        if self.y+self.height>shape[0] or self.x+self.width>shape[1]:
            raise ValueError("raster window exceeds bounds")

@runtime_checkable
class RasterReader(Protocol):
    @property
    def shape(self) -> tuple[int,int]: ...
    @property
    def dtype(self) -> np.dtype: ...
    def read(self, window: RasterWindow) -> np.ndarray: ...
