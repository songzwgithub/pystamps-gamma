"""New stable GAMMA interface over the existing production readers."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from pystamps.core import AcquisitionAxis, InterferogramNetwork, RasterWindow
from pystamps.io.gamma.binary import GammaRasterLayout, resolve_gamma_raster_layout, read_gamma_raster, sample_gamma_raster
from pystamps.io.gamma.discovery import GammaSbasProject, load_gamma_sbas_project

@dataclass(frozen=True, slots=True)
class GammaRasterReader:
    layout: GammaRasterLayout

    @classmethod
    def open(cls, path: str | Path, **kwargs) -> GammaRasterReader:
        return cls(resolve_gamma_raster_layout(path, **kwargs))

    @property
    def shape(self) -> tuple[int,int]:
        return self.layout.length, self.layout.width

    @property
    def dtype(self) -> np.dtype:
        return self.layout.dtype.output_dtype

    def read(self, window: RasterWindow) -> np.ndarray:
        window.validate(self.shape)
        return read_gamma_raster(self.layout.path, width=self.shape[1], length=self.shape[0],
            dtype=self.layout.dtype.name, x0=window.x, y0=window.y,
            nx=window.width, ny=window.height)

    def sample(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        rows=np.asarray(rows); cols=np.asarray(cols)
        if rows.shape != cols.shape or rows.ndim != 1 or rows.dtype.kind not in "iu" or cols.dtype.kind not in "iu":
            raise ValueError("aligned one-dimensional integer row/column coordinates required")
        return sample_gamma_raster(self.layout.path, rows, cols, width=self.shape[1],
            length=self.shape[0], dtype=self.layout.dtype.name)

@dataclass(frozen=True, slots=True)
class GammaProject:
    source: GammaSbasProject
    network: InterferogramNetwork

    @classmethod
    def from_source(cls, source: GammaSbasProject) -> GammaProject:
        def iso(date: str) -> str:
            return f"{date[:4]}-{date[4:6]}-{date[6:8]}"
        dates = [a.date for a in source.acquisitions]
        axis = AcquisitionAxis(np.array([iso(d) for d in dates], dtype="datetime64[D]"))
        lookup = {d:i for i,d in enumerate(dates)}
        pairs = np.asarray([(lookup[f.master_date],lookup[f.slave_date]) for f in source.interferograms], dtype=np.int64).reshape(-1,2)
        return cls(source, InterferogramNetwork(axis,pairs))

    def rslc(self, index: int) -> GammaRasterReader:
        if not 0 <= index < len(self.source.acquisitions):
            raise IndexError(index)
        a = self.source.acquisitions[index]
        return GammaRasterReader.open(a.rslc, parameter_file=a.par)

    def interferogram(self, index: int) -> GammaRasterReader:
        if not 0 <= index < len(self.source.interferograms):
            raise IndexError(index)
        f = self.source.interferograms[index]
        return GammaRasterReader.open(f.diff, width=self.source.width,
            length=self.source.length, dtype="fcomplex")

def import_gamma_project(root: str | Path, **kwargs) -> GammaProject:
    return GammaProject.from_source(load_gamma_sbas_project(root, **kwargs))
