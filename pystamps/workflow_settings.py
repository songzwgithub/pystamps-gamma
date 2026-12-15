"""Typed configuration for existing GAMMA preparation and StaMPS parameters."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import uuid


@dataclass(frozen=True, slots=True)
class GammaPrepareConfig:
    # Defaults exactly reproduce ensure_stage1_dataset before this migration.
    candidate_source: str = 'rslc_sbas'
    da_threshold: float = 0.60
    min_valid_fraction: float = 0.90
    block_rows: int = 2048
    mli_is_power: bool = True
    normalize_per_image: bool = False
    range_looks: int | None = None
    azimuth_looks: int | None = None
    reference_date: str | None = None
    max_invalid_interferograms: int = 1
    minimum_patch_candidates: int = 20
    auto_patch_layout: bool = True
    patches: dict = field(default_factory=dict)
    ps_optimization: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.candidate_source not in {'rslc_sbas', 'mli'}:
            raise ValueError('gamma_prepare.candidate_source: rslc_sbas or mli')
        if not math.isfinite(self.da_threshold) or self.da_threshold <= 0:
            raise ValueError('gamma_prepare.da_threshold must be positive')
        if not 0 < self.min_valid_fraction <= 1:
            raise ValueError('gamma_prepare.min_valid_fraction must be in (0,1]')
        for name in ('block_rows','range_looks','azimuth_looks','minimum_patch_candidates','max_invalid_interferograms'):
            v = getattr(self, name)
            if v is None and name in {'range_looks','azimuth_looks'}:
                continue
            minimum = 0 if name == 'max_invalid_interferograms' else 1
            if type(v) is not int or v < minimum:
                raise ValueError(f'gamma_prepare.{name} must be an integer >= {minimum}')
        if type(self.mli_is_power) is not bool or type(self.normalize_per_image) is not bool:
            raise ValueError('gamma_prepare amplitude switches must be boolean')
        if type(self.auto_patch_layout) is not bool:
            raise ValueError('gamma_prepare.auto_patch_layout must be boolean')
        if not isinstance(self.patches,dict) or not isinstance(self.ps_optimization,dict):
            raise ValueError('gamma_prepare patches and ps_optimization must be mappings')
        # Validate before launching any project work; imports are lazy to avoid cycles.
        if self.patches:
            from pystamps.prep.gamma_patches import PatchConfig
            PatchConfig(**self.patches)
        if self.ps_optimization:
            from pystamps.prep.gamma_ps_optimization import PSOptimizationConfig
            PSOptimizationConfig(**self.ps_optimization)
        if self.reference_date is not None:
            from datetime import datetime
            if not isinstance(self.reference_date, str) or len(self.reference_date) != 8:
                raise ValueError('gamma_prepare.reference_date must be quoted YYYYMMDD')
            datetime.strptime(self.reference_date, '%Y%m%d')


# Earliest consuming compatibility step, type/range or real implemented method.
# Null means keep the existing parms.mat value (not reset to a new default).
PARAMETERS = {
    'filter_grid_size': (2, 'positive'),
    'clap_win': (2, 'int_positive'),
    'clap_low_pass_wavelength': (2, 'positive'),
    'clap_alpha': (2, 'nonnegative'),
    'clap_beta': (2, 'nonnegative'),
    'max_topo_err': (2, 'nonnegative'),
    'gamma_change_convergence': (2, 'positive'),
    'gamma_max_iterations': (2, 'int_positive'),
    'select_method': (3, ('PERCENT','DENSITY')),
    'percent_rand': (3, 'percent'),
    'density_rand': (3, 'nonnegative'),
    'gamma_stdev_reject': (3, 'nonnegative'),
    'weed_standard_dev': (4, 'positive'),
    'weed_max_noise': (4, 'positive'),
    'weed_time_win': (4, 'positive'),
    'weed_zero_elevation': (4, ('y','n')),
    'weed_neighbours': (4, ('y','n')),
    'unwrap_method': (6, ('3D','3D_NEW','3D_SMALL_DEF','3D_QUICK','3D_NO_DEF','2D')),
    'unwrap_grid_size': (6, 'positive'),
    'unwrap_gold_n_win': (6, 'int_positive'),
    'unwrap_time_win': (6, 'positive'),
    'unwrap_la_error_flag': (6, ('y','n')),
    # The SCN selection affects phase selection in Stage 7 as well.
    'scn_kriging_flag': (7, ('y','n')),
    'scn_time_win': (8, 'positive'),
    'scn_wavelength': (8, 'positive'),
}

# Only execution knobs already consumed by production functions. No arbitrary
# environment injection, and null leaves the existing environment/default alone.
TUNING = {
    'snaphu_workers': ('PYSTAMPS_STAGE6_SNAPHU_WORKERS','workers'),
    'grid_ifg_batch': ('PYSTAMPS_STAGE6_GRID_IFG_BATCH','int_positive'),
    'grid_window_batch': ('PYSTAMPS_STAGE6_GRID_WINDOW_BATCH','int_positive'),
    'grid_fft_workers': ('PYSTAMPS_STAGE6_GRID_FFT_WORKERS','int_positive'),
    'grid_outer_workers': ('PYSTAMPS_STAGE6_GRID_OUTER_WORKERS','int_positive'),
    'grid_cpu_fraction': ('PYSTAMPS_STAGE6_GRID_CPU_FRACTION','fraction'),
    'grid_memory_fraction': ('PYSTAMPS_STAGE6_GRID_MEMORY_FRACTION','memory_fraction'),
    'sb_cov_chunk': ('PYSTAMPS_STAGE6_SB_COV_CHUNK','int_positive'),
    'sb_invert_chunk': ('PYSTAMPS_STAGE6_SB_INVERT_CHUNK','int_positive'),
    'scn_graph_solver': ('PYSTAMPS_SCN_KRIG_GRAPH_SOLVER',('auto','amg','jacobi')),
    'scn_exact_workers': ('PYSTAMPS_SCN_KRIG_EXACT_WORKERS','int_positive'),
    'scn_exact_chunk': ('PYSTAMPS_SCN_KRIG_EXACT_CHUNK','int_positive'),
}


def _validate(v, rule, name):
    if isinstance(rule, tuple):
        if v not in rule:
            raise ValueError(f'{name} must be one of {rule}')
        return
    if rule == 'workers' and v == 'auto':
        return
    if rule in {'int_positive','workers'}:
        if type(v) is not int or v < 1:
            raise ValueError(f'{name} must be a positive integer')
        return
    if type(v) not in {int,float} or not math.isfinite(v):
        raise ValueError(f'{name} must be a finite number')
    ok = {'positive': v>0, 'nonnegative': v>=0, 'percent': 0<=v<=100,
          'fraction': 0<v<=1, 'memory_fraction': 0<v<=.95}[rule]
    if not ok:
        raise ValueError(f'{name} outside permitted range ({rule})')


def validate_settings(values, schema, section):
    if not isinstance(values, dict):
        raise ValueError(f'{section} must be a mapping')
    unknown = set(values) - set(schema)
    if unknown:
        raise ValueError(f'unknown {section} options: {sorted(unknown)}')
    for key,v in values.items():
        if v is not None:
            _validate(v, schema[key][1], f'{section}.{key}')
    return dict(values)


def execution_environment(values):
    values = validate_settings(values, TUNING, 'runtime_tuning')
    return {TUNING[k][0]: str(v) for k,v in values.items() if v is not None}


def prep_signature(config):
    return asdict(config)


def check_prepared(root, config):
    """Never silently reuse candidates created with different prep settings."""
    marker = Path(root) / '.pystamps-gamma-prepare.json'
    if marker.is_file():
        old = json.loads(marker.read_text(encoding='utf-8'))
        if old != prep_signature(config):
            raise ValueError('gamma_prepare changed; use a new work_dir to regenerate Stage 1 safely')
    elif config != GammaPrepareConfig():
        raise ValueError('existing Stage-1 data have no preparation signature; use a new work_dir for non-default gamma_prepare')


def record_prepared(root, config):
    path = Path(root) / '.pystamps-gamma-prepare.json'
    fd, name = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as out:
            json.dump(prep_signature(config), out, indent=2, sort_keys=True)
            out.write('\n')
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)


def apply_stamps_parameters(root, values, start_step, *, dry_run=False,
                            gacos_enabled=False, deramp_enabled=False):
    """Update only explicit supported scalar options in a small MAT-v5 file.

    Compare current values, enforce earliest affected step, preserve all other
    MATLAB variables and save a backup. Never rewrite a historical HDF5 file.
    """
    import numpy as np
    from scipy.io import loadmat, savemat
    values = validate_settings(values, PARAMETERS, 'stamps_parameters')
    requested = {k:v for k,v in values.items() if v is not None}
    if requested.get('scn_kriging_flag') == 'y' and (gacos_enabled or deramp_enabled):
        raise ValueError('StaMPS parity kriging requires GACOS and post_unwrap_deramp disabled')
    if not requested:
        return {}
    path = Path(root) / 'parms.mat'
    # Patch-local parameters would shadow the configured project parameters.
    shadow=[q for q in Path(root).glob('PATCH_*/parms.mat') if q.resolve()!=path.resolve()]
    if shadow:
        raise ValueError(f'patch-local parms.mat shadows project overrides: {shadow[0]}')
    if not path.is_file():
        if dry_run and start_step == 1:
            return requested
        raise FileNotFoundError(f'no parms.mat: {path}')
    try:
        old = loadmat(path, squeeze_me=False, struct_as_record=False)
    except (ValueError,NotImplementedError) as exc:
        raise ValueError('parameter overrides require standard MATLAB-v5 parms.mat; no rewrite performed') from exc
    changed = {}
    for key,value in requested.items():
        a = np.asarray(old.get(key, []))
        if isinstance(value,str):
            if a.dtype.kind in 'US':
                current = ''.join(a.astype(str).ravel()).strip()
            elif a.dtype.kind in 'iu' and a.size:
                current = ''.join(chr(int(x)) for x in a.ravel() if int(x))
            else:
                current = None
            equal = current == value
        else:
            equal = a.size == 1 and a.dtype.kind in 'fiu' and float(a.ravel()[0]) == float(value)
        if not equal:
            changed[key] = value
    if not changed:
        return {}
    earliest = min(PARAMETERS[k][0] for k in changed)
    if start_step > earliest:
        raise ValueError(f'changed StaMPS parameters {sorted(changed)} require --start-step <= {earliest}')
    if dry_run:
        return changed
    pending = pending_parameter_step(root)
    _write_pending(root, min(earliest, pending) if pending is not None else earliest)
    payload = {k:v for k,v in old.items() if not k.startswith('__')}
    payload.update(changed)
    backup = path.parent / '.pystamps-config-backups'
    backup.mkdir(exist_ok=True)
    shutil.copy2(path,backup/f'parms.{uuid.uuid4().hex}.mat')
    fd,tmp = tempfile.mkstemp(prefix='parms.',suffix='.tmp',dir=path.parent)
    os.close(fd)
    try:
        savemat(tmp,payload,appendmat=False,long_field_names=True,do_compression=False)
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    print(f'[PARAMETERS] updated {sorted(changed)}; earliest affected step={earliest}',flush=True)
    return changed


def pending_parameter_step(root):
    marker = Path(root) / '.pystamps-parameter-pending.json'
    if not marker.is_file():
        return None
    step = json.loads(marker.read_text(encoding='utf-8'))['next_step']
    if type(step) is not int or not 1 <= step <= 8:
        raise ValueError(f'invalid pending step marker: {marker}')
    return step


def check_pending_parameters(root,start_step,end_step):
    step = pending_parameter_step(root)
    if step is not None and end_step >= step and start_step > step:
        raise ValueError(f'previous parameter changes require step {step} before running step {start_step}')


def _write_pending(root,step):
    path = Path(root) / '.pystamps-parameter-pending.json'
    fd,name=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as out:
            json.dump({'next_step':step},out); out.write('\n'); out.flush(); os.fsync(out.fileno())
        os.replace(name,path)
    finally: Path(name).unlink(missing_ok=True)


def advance_pending_parameters(root,start_step,end_step):
    """Called only after a successful complete selected compatibility range."""
    step=pending_parameter_step(root)
    if step is not None and start_step<=step<=end_step:
        if end_step>=8:
            (Path(root)/'.pystamps-parameter-pending.json').unlink()
        else:
            _write_pending(root,end_step+1)
