"""Physical GAMMA geometry for multi-look differential phase observations.

Reuse the production TCN baseline and radar-centre geometry functions. Signs
are explicit; a common co-registered radar origin is a precondition. Do not
resample raw wrapped phase or identify a multilooked phase with one SLC pixel.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True, slots=True)
class MultilookGrid:
    slc_shape: tuple[int, int]
    ifg_shape: tuple[int, int]
    range_looks: int
    azimuth_looks: int

    def __post_init__(self):
        for source, target, looks in zip(self.slc_shape, self.ifg_shape,
                                         (self.azimuth_looks, self.range_looks)):
            if type(looks) is not int or looks < 1 or source < 1 or target < 1:
                raise ValueError('positive radar sizes and integer looks required')
            # Accept complete looks only; a partial last cell has a different support.
            if target != source // looks:
                raise ValueError('DIFF must represent complete looks on the declared coextensive RSLC grid')

    def centers(self, rows, cols):
        r, c = np.asarray(rows), np.asarray(cols)
        if r.ndim != 1 or r.shape != c.shape or r.dtype.kind not in 'iu' or c.dtype.kind not in 'iu':
            raise ValueError('aligned integer multilook coordinates required')
        if np.any(r < 0) or np.any(c < 0) or np.any(r >= self.ifg_shape[0]) or np.any(c >= self.ifg_shape[1]):
            raise ValueError('point outside multilook radar grid')
        return (r.astype(float)*self.azimuth_looks+(self.azimuth_looks-1)/2,
                c.astype(float)*self.range_looks+(self.range_looks-1)/2)

    def bounds(self, row, col):
        self.centers(np.asarray([row]), np.asarray([col]))
        return (row*self.azimuth_looks, (row+1)*self.azimuth_looks,
                col*self.range_looks, (col+1)*self.range_looks)


def height_phase_coefficient(bperp_m, slant_range_m, incidence_rad, wavelength_m, *, sign):
    if sign not in (-1, 1) or not np.isfinite(wavelength_m) or wavelength_m <= 0:
        raise ValueError('explicit topographic phase sign and positive wavelength required')
    b = np.asarray(bperp_m, dtype=float)
    r = np.asarray(slant_range_m, dtype=float)
    inc = np.asarray(incidence_rad, dtype=float)
    if not np.isfinite(b).all() or not np.isfinite(r).all() or not np.isfinite(inc).all() or np.any(r<=0) or np.any((inc<=0)|(inc>=np.pi/2)):
        raise ValueError('invalid physical radar geometry')
    return sign*(4*np.pi/wavelength_m)*b/(r*np.sin(inc))


def velocity_phase_coefficient(dates, pairs, wavelength_m, *, sign):
    """Radians per mm/year of positive-toward-radar LOS velocity."""
    day = np.asarray(dates, dtype='datetime64[D]'); e = np.asarray(pairs)
    if day.ndim != 1 or np.isnat(day).any() or len(np.unique(day)) != len(day):
        raise ValueError('unique acquisition dates required')
    if e.ndim != 2 or e.shape[1] != 2 or e.dtype.kind not in 'iu' or not len(e) or e.min()<0 or e.max()>=len(day) or np.any(e[:,0]==e[:,1]):
        raise ValueError('invalid directed IFG pairs')
    if sign not in (-1,1) or not np.isfinite(wavelength_m) or wavelength_m<=0:
        raise ValueError('explicit LOS phase sign and positive wavelength required')
    dt=(day[e[:,1]]-day[e[:,0]]).astype(np.int64)/365.2425
    return sign*4*np.pi/(1000*wavelength_m)*dt


@dataclass(frozen=True, slots=True)
class GammaArcGeometry:
    radar: object
    grid: MultilookGrid
    points: object
    baselines: tuple
    velocity_rad_per_mm_yr: np.ndarray
    topo_sign: int
    los_sign: int
    geometry_epoch: int

    @classmethod
    def from_project(cls, project, rows, cols, *, geometry_epoch=0, range_looks=None,
                     azimuth_looks=None, topo_sign, los_sign, phase_geometry_confirmed):
        if phase_geometry_confirmed is not True:
            raise ValueError('confirm DIFF flat-earth/DEM subtraction, TCN orientation and common RSLC/DIFF origin')
        from pystamps.prep.gamma_geometry import (build_radar_geometry, calculate_candidate_geometry,
                                                  read_baseline_model)
        src=project.source
        if not 0<=geometry_epoch<len(src.acquisitions): raise ValueError('invalid geometry acquisition index')
        acq=src.acquisitions[geometry_epoch]
        if src.width is None or src.length is None: raise ValueError('GAMMA DIFF dimensions unknown')
        radar=build_radar_geometry(acq.par,multilook_width=src.width,multilook_length=src.length,
                  mli_parameter_file=acq.mli_par,range_looks=range_looks,azimuth_looks=azimuth_looks)
        grid=MultilookGrid((radar.rslc_length,radar.rslc_width),(src.length,src.width),
                            radar.range_looks,radar.azimuth_looks)
        rr,cc=grid.centers(rows,cols)
        points=calculate_candidate_geometry(rows,cols,radar)
        if not np.allclose(points.azimuth_original,rr) or not np.allclose(points.range_original,cc):
            raise ValueError('inconsistent radar centre mapping')
        if not np.isfinite(radar.prf) or radar.prf<=0: raise ValueError('invalid radar PRF')
        # Validate denominator and signs even before the first baseline is read.
        height_phase_coefficient(np.zeros_like(rr),points.slant_range,points.incidence_angle,radar.wavelength,sign=topo_sign)
        baselines=tuple(read_baseline_model(i.base) for i in src.interferograms)
        v=velocity_phase_coefficient(project.network.acquisitions.dates,project.network.pairs,radar.wavelength,sign=los_sign)
        return cls(radar,grid,points,baselines,v,topo_sign,los_sign,geometry_epoch)

    def height_column(self, index):
        from pystamps.prep.gamma_geometry import calculate_bperp_column
        b=calculate_bperp_column(self.points,self.radar,self.baselines[index])
        return height_phase_coefficient(b,self.points.slant_range,self.points.incidence_angle,
                                        self.radar.wavelength,sign=self.topo_sign)
