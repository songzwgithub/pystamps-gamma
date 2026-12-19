#!/usr/bin/env python3
"""Apply the first v2 refactor to the checked-out pySTAMPS-GAMMA tree.
Run from the repository root in pystamps-v2. Does not commit or push.
"""
from pathlib import Path
import ast
import subprocess
import textwrap
import re

ROOT = Path.cwd()
BASE = 'f80f968c77b763f3be138c3d802e71abd7f6d799'
if not (ROOT / 'pystamps/pipeline/ported.py').is_file():
    raise SystemExit('Run from the pystamps-gamma-v2 repository root')
head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
if head != BASE:
    raise SystemExit(f'Expected baseline {BASE}; got {head}')
branch = subprocess.check_output(['git', 'branch', '--show-current'], text=True).strip()
if branch != 'refactor/v2-architecture':
    raise SystemExit(f'Unexpected branch: {branch}')
changes = {}
def get(path):
    p = ROOT / path
    return changes.get(path, p.read_text(encoding='utf-8')) if p.exists() else changes[path]
def put(path, content):
    if path.endswith('.py'):
        ast.parse(content, filename=path)
    changes[path] = content

def new(path, content):
    if (ROOT / path).exists():
        raise RuntimeError(f'Refusing to overwrite new file: {path}')
    put(path, textwrap.dedent(content).lstrip('\n'))

# R00: keep the current Conda interpreter, not a second uv environment.
paths = ['crates/pystamps-core/src/native_stage'+str(i)+'.rs' for i in (1,2,3,4,5,7)] + ['crates/pystamps-mat/src/lib.rs']
for path in paths:
    s = get(path)
    t, n = re.subn(r'Command::new\("uv"\)\s*\.args\(\["run", "python", "-c",', 'Command::new(std::env::var_os("PYSTAMPS_TEST_PYTHON").unwrap_or_else(|| "python".into()))\n            .args(["-c",', s)
    if n == 0:
        raise RuntimeError(f'Python test runner anchor missing: {path}')
    t = t.replace('uv run python should be available for pySTAMPS tests', 'configured Python should be available for pySTAMPS tests')
    put(path,t)

# Keep the external golden tests intact; make their separate invocation explicit.
p = paths[0]
s = get(p)
for name in ['validation_stage1_ps1_ij_matches_golden_for_representative_patches', 'validation_stage1_ij_parity_rejects_zero_based_shifts']:
    old = f'    #[test]\n    fn {name}()'
    assert s.count(old) == 1, name
    s = s.replace(old, f'    #[test]\n    #[ignore = "requires external StaMPS golden dataset; run explicitly"]\n    fn {name}()', 1)
old='        workspace_root().join("inputs_and_outputs/InSAR_dataset_test")'
assert s.count(old)==1
s=s.replace(old, '''        std::env::var_os("PYSTAMPS_GOLDEN_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| workspace_root().join("inputs_and_outputs/InSAR_dataset_test"))''',1)
put(p,s)

# Stage 8: compare separate Python calculation against Rust output, not Rust vs itself.
p='crates/pystamps-core/src/native_stage8.rs'
s=get(p)
start=s.index('        let observed = MatData::read_selected(',s.index('    fn synthetic_stage8_matches_python_space_time_reference()'))
end=s.index('        fs::remove_dir_all(root).unwrap();',start)
s=s[:start]+'''        let reference_script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/reference_stage8.py");
        let output = std::process::Command::new(
            std::env::var_os("PYSTAMPS_TEST_PYTHON").unwrap_or_else(|| "python".into()),
        )
        .arg(reference_script)
        .arg(&rust_root)
        .output()
        .expect("configured Python should be available for Stage 8 reference test");
        assert!(
            output.status.success(),
            "Stage 8 independent Python comparison failed: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
'''+s[end:]
old='    use pystamps_parity::{compare_fixture_artifacts, ArtifactComparisonSpec, ParityTolerance};\n'
assert s.count(old)==1
s=s.replace(old,'',1)
start=s.index('    fn assert_matrix_close(')
end=s.index('    fn temp_root(',start)
s=s[:start]+s[end:]
put(p,s)
new('tests/reference_stage8.py', '''
    """Independent Python execution on a Rust-generated single-master fixture."""
    from pathlib import Path
    import sys
    import numpy as np
    from pystamps.io.mat import read_mat
    from pystamps.pipeline.ported import (
        _as_ps_ifg_complex, _build_single_master_ifg_geometry,
        _compute_active_single_master_uw_space_time, _mat_scalar,
    )

    def compare(root: Path) -> None:
        ps = read_mat(root / "ps2.mat")
        grid = read_mat(root / "uw_grid.mat")
        interp = read_mat(root / "uw_interp.mat")
        parms = read_mat(root / "parms.mat")
        rust = read_mat(root / "uw_space_time.mat")
        def scalar(source, key, default):
            return float(_mat_scalar(source.get(key, default), default))
        day = np.asarray(ps["day"], dtype=np.float64).reshape(-1)
        bp = np.asarray(ps["bperp"], dtype=np.float64).reshape(-1)
        master = int(scalar(ps, "master_ix", 1))
        n_ifg = int(scalar(ps, "n_ifg", len(day)))
        ix, _ = _build_single_master_ifg_geometry(n_ifg, master)
        kmax = scalar(parms, "max_topo_err", 20.) / (
            scalar(parms, "lambda", .0555) * scalar(ps, "mean_range", 830000.)
            * np.sin(scalar(ps, "mean_incidence", np.deg2rad(23.))) / (4*np.pi)
        )
        ph = _as_ps_ifg_complex(grid["ph"], int(scalar(grid, "n_ps", 0)), "uw_grid.ph").astype(np.complex64)
        edges = np.asarray(interp["edgs"], dtype=np.float64)
        g, _, _, noise, space = _compute_active_single_master_uw_space_time(
            ph, edges, day=day-day[master-1], master_ix=master,
            bperp=bp[ix-1], unwrap_ifg=ix,
            time_win=scalar(parms, "unwrap_time_win", 730.),
            n_trial_wraps=np.ptp(bp)*kmax/(2*np.pi),
        )
        # For this fixture the original spatial differences are unambiguous.
        expected = np.angle(ph[edges[:,2].astype(int)-1] * np.conj(ph[edges[:,1].astype(int)-1]))
        np.testing.assert_allclose(space, expected, atol=1e-5, rtol=0)
        for name, reference in (("G",g),("dph_noise",noise),("dph_space_uw",space)):
            actual=np.asarray(rust[name])
            assert actual.shape == reference.shape, (name,actual.shape,reference.shape)
            assert np.isfinite(actual).all() and np.isfinite(reference).all(), name
            print(name, "max_abs=",float(np.max(np.abs(actual-reference))))
            np.testing.assert_allclose(actual,reference,atol=1e-5,rtol=0,err_msg=name)
        print("STAGE8_INDEPENDENT_REFERENCE_PASS")

    if __name__ == "__main__":
        compare(Path(sys.argv[1]))
''')

# R01: establish small, actual data interfaces before moving legacy algorithms.
new('pystamps/core/__init__.py', '''
    """Storage-independent InSAR data contracts (no Stage dependencies)."""
    from .observations import AcquisitionAxis, InterferogramNetwork, RasterWindow, RasterReader
    __all__ = ["AcquisitionAxis", "InterferogramNetwork", "RasterWindow", "RasterReader"]
''')
new('pystamps/core/observations.py', '''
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
''')
new('pystamps/io/gamma/__init__.py', '''
    from .reader import GammaRasterReader, GammaProject, import_gamma_project
    __all__ = ["GammaRasterReader", "GammaProject", "import_gamma_project"]
''')
new('pystamps/io/gamma/reader.py', '''
    """New stable GAMMA interface over the existing production readers."""
    from __future__ import annotations
    from dataclasses import dataclass
    from pathlib import Path
    import numpy as np
    from pystamps.core import AcquisitionAxis, InterferogramNetwork, RasterWindow
    from pystamps.prep.gamma_binary import GammaRasterLayout, resolve_gamma_raster_layout, read_gamma_raster
    from pystamps.prep.gamma_sbas import GammaSbasProject, load_gamma_sbas_project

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
''')
new('tests/test_v2_core_gamma.py', '''
    import numpy as np
    import pytest
    from pystamps.core import AcquisitionAxis, InterferogramNetwork, RasterReader, RasterWindow
    from pystamps.io.gamma import GammaProject, GammaRasterReader
    from pystamps.prep.gamma_sbas import GammaAcquisition, GammaInterferogram, GammaSbasProject
    from pystamps.prep.gamma_binary import read_gamma_raster

    def test_acquisition_network_order_and_validation():
        dates = AcquisitionAxis(np.array(["2020-01-13","2020-01-01","2020-01-25"]))
        network = InterferogramNetwork(dates, np.array([[1,0],[0,2],[2,1]]))
        np.testing.assert_array_equal(network.temporal_baseline_days,[12,12,-24])
        assert not network.pairs.flags.writeable
        with pytest.raises(ValueError):
            InterferogramNetwork(dates, np.array([[0,3]]))
        with pytest.raises(ValueError):
            InterferogramNetwork(dates, np.array([[1,1]]))
        with pytest.raises(ValueError):
            InterferogramNetwork(dates, np.array([[0.,1.]]))
        with pytest.raises(ValueError):
            AcquisitionAxis(np.array(["2020-01-01","2020-01-01"]))

    @pytest.mark.parametrize("kind",["fcomplex","float","scomplex"])
    def test_gamma_window_matches_legacy(tmp_path,kind):
        path = tmp_path / "image.bin"
        a = np.arange(30).reshape(5,6)
        if kind == "fcomplex":
            (a+1j*(a+2)).astype(">c8").tofile(path)
            expected = (a+1j*(a+2)).astype(np.complex64)
        elif kind == "scomplex":
            np.stack([a,a+2],axis=-1).astype(">i2").tofile(path)
            # Preserve the production SCOMPLEX conversion convention.
            expected = read_gamma_raster(path,width=6,length=5,dtype=kind)
        else:
            a.astype(">f4").tofile(path)
            expected = a.astype(np.float32)
        reader = GammaRasterReader.open(path,width=6,length=5,dtype=kind)
        assert isinstance(reader,RasterReader)
        assert reader.shape == (5,6)
        window = RasterWindow(2,1,3,2)
        actual = reader.read(window)
        np.testing.assert_array_equal(actual,expected[1:3,2:5])
        assert actual.dtype == reader.dtype
        with pytest.raises(ValueError):
            reader.read(RasterWindow(5,0,2,1))

    def test_gamma_project_preserves_directed_pairs(tmp_path):
        a=GammaAcquisition(1,"20200113",tmp_path/"a",tmp_path/"a.par",None,None)
        b=GammaAcquisition(2,"20200101",tmp_path/"b",tmp_path/"b.par",None,None)
        f=GammaInterferogram(1,2,1,b.date,a.date,tmp_path/"diff",tmp_path/"base",None,None,None)
        source=GammaSbasProject(tmp_path,tmp_path/"RSLC_tab",tmp_path/"itab",tmp_path,tmp_path,tmp_path,(a,b),(f,),6,5,True)
        p=GammaProject.from_source(source)
        np.testing.assert_array_equal(p.network.pairs,[[1,0]])
        np.testing.assert_array_equal(p.network.temporal_baseline_days,[12])
''')
new('docs/V2_ARCHITECTURE.md', '''
    # V2 architecture migration: R00/R01

    Baseline: f80f968c77b763f3be138c3d802e71abd7f6d799.

    ## R00 verification

    The test interpreter is set by `PYSTAMPS_TEST_PYTHON` (default `python`).
    Run `python -m pytest tests -v` and `cargo test --release --workspace -- --test-threads=1`.
    The two external Stage 1 golden tests remain separate and must be run with
    `PYSTAMPS_GOLDEN_ROOT=/path/to/InSAR_dataset_test cargo test --release -p pystamps-core --lib validation_stage1 -- --ignored --test-threads=1`.
    Without the actual dataset their status is BLOCKED, not PASS.

    The Stage 8 single-master test now runs the existing Python scientific
    implementation on the same input fixture and compares G, dph_noise and
    dph_space_uw at the original 1e-5 absolute tolerance. It additionally checks
    the known spatial phase differences. The old hardcoded first noise value
    -0.043821227 rad differed from Rust -0.05369362 rad. Independent evaluation
    of the current formula gives approximately -0.05369363 rad. This changes
    the parity test, not the production algorithm; it is not MATLAB certification.

    ## R01 contracts

    `core` contains storage-independent metadata and window interfaces. The
    `io.gamma` adapter uses existing GAMMA project discovery and binary readers.
    Source ordering is preserved, pair indices are zero-based, and master/slave
    orientation is explicit. No physical phase sign is inferred from dates.
    A window is required for raster reads. Raw SLC and DIFF files are not copied
    into another store. Existing StaMPS workflows are unchanged.

    These first contracts are deliberately small. Next migrate the production
    GAMMA preparation path through them and benchmark on a real project;
    then extract reusable scientific kernels and add resource-aware execution.
    Neither native full-chain parity nor production throughput is certified by
    these synthetic tests alone.
''')
# Validate the prior Stage 5 fix exists, and refuse if user has unreviewed changes elsewhere.
assert 'STAGE5_MODE_AWARE_DISPATCH_V2' in get('pystamps/pipeline/ported.py'), 'Apply the already verified Stage 5 patch first'
for path in changes:
    p=ROOT/path
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(changes[path],encoding='utf-8')
    print('[WRITE]',path)
print('[DONE] R00/R01 source changes written. Run the verification commands before committing.')
