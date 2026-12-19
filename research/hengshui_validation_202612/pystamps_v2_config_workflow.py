#!/usr/bin/env python3
"""One-shot configuration/application migration on 9e1f4aa.

Adds a MintPy-style project template, step selection and explicit existing
algorithm settings. Runs full available regressions before optional push.
Does not execute any real GAMMA project or alter its data during migration.
"""
from __future__ import annotations
import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys
import time

BASE='9e1f4aa'
BRANCH='refactor/v2-architecture'
MARKER='docs/V2_APPLICATION.md'
VERSION='pystamps/_version.py'
FILES = {'docs/V2_APPLICATION.md': '# Configurable project application\n'
                           '\n'
                           '`pystamps process` uses the packaged production defaults plus a project YAML\n'
                           "(template values override defaults recursively, following MintPy's template\n"
                           'concept). `pystamps -g` writes the full documented template. The existing\n'
                           '`run`, `plan`, `status`, `control-estimate`, `ds-link`, and `hybrid-fuse` '
                           'remain\n'
                           'available. No change to numerical kernels or default production parameters.\n'
                           '\n'
                           '## Run a project\n'
                           '\n'
                           '```sh\n'
                           'pystamps -g pystamps.yaml\n'
                           'pystamps process pystamps.yaml --show-config\n'
                           'pystamps process pystamps.yaml --plan\n'
                           'pystamps process pystamps.yaml --end scatterers.merge\n'
                           'pystamps process pystamps.yaml --dostep phase.unwrap\n'
                           'pystamps process pystamps.yaml --start corrections.scla\n'
                           'pystamps process pystamps.yaml --dostep products.export\n'
                           '```\n'
                           '\n'
                           'The production profile delegates to the existing audited compatibility runner\n'
                           'and its stage-level provenance. Its public tasks are `gamma.prepare`,\n'
                           '`scatterers.coherence`, `scatterers.select`, `scatterers.weed`,\n'
                           '`scatterers.merge`, `phase.unwrap`, `corrections.scla`, `corrections.scn`, and\n'
                           '`products.export`. GACOS and optional post-unwrapping deramp remain part of\n'
                           'phase materialization before SCLA/SCN; they are not falsely advertised as\n'
                           'independently executable tasks. SCLA uses the implemented L2 path. The SCN\n'
                           "selector is `stamps_parameters.scn_kriging_flag` (`'n'` filter, `'y'` kriging);\n"
                           'parity kriging requires GACOS and the additional deramp disabled. The\n'
                           'managed production profile requires Python orchestration, but uses the\n'
                           'existing native/GPU/CPU kernel dispatch. Legacy native CLI is unchanged.\n'
                           '\n'
                           'The `gamma_prepare` section controls candidate source, dispersion, valid\n'
                           'fraction, multilooking, reference date, PS thinning and patch settings.\n'
                           'The original defaults are retained. For new candidate preparation a\n'
                           'signature is written; changed preparation settings require a new work_dir.\n'
                           'Do not overwrite a prepared historical directory whose candidate parameters\n'
                           'are unknown. `stamps_parameters` overrides only supported scalar variables\n'
                           'in MATLAB-v5 `parms.mat`. Null means preserve the current value. The file is\n'
                           'backed up before atomic replacement. A pending-step receipt prevents skipping\n'
                           'known downstream steps after scalar parameter changes. When changing other\n'
                           'production scientific configuration (e.g. IFG selection, reference, GACOS),\n'
                           'choose the earliest affected task and run all affected downstream tasks;\n'
                           'legacy provenance is checked within selected steps. The new application is\n'
                           'not a general DAG engine for the legacy runner. For all production output\n'
                           'comparison use `v2-acceptance` on separately generated products.\n'
                           '\n'
                           '## Research profiles\n'
                           '\n'
                           'Set `application.workflow` to `adaptive-psi`, `ds-link`, or `hybrid-psds`.\n'
                           'The hybrid plan is `control.estimate`, `ds.link`, `hybrid.fuse`; the last\n'
                           'requires current receipts from both predecessor tasks. Each scientific step\n'
                           'is driven by the existing command and its configuration. Control\n'
                           '`method: ols` explicitly omits robust scales; `method: huber` requires\n'
                           '`parameter_scales` in its NPZ. DS has implemented `evd_ks` only; the hybrid\n'
                           'method is `multi_anchor`. The existing physical NPZ designs, candidates,\n'
                           'references, phase signs and calibration confirmations remain required.\n'
                           'No automatic PS/DS displacement or APS correction is implied.\n'
                           '\n'
                           'The template directory is the managed invocation cwd. `paths.work_dir` is\n'
                           'relative to that directory, `paths.data_dir` is relative to work_dir (legacy\n'
                           'convention); component paths use existing GAMMA discovery. Research input\n'
                           'NPZs are relative to the template directory, output HDF5 paths to work_dir.\n'
                           'Use absolute paths to avoid ambiguity. `--plan` reports missing mandatory\n'
                           'research fields without reading GAMMA data. `--status` reports the last\n'
                           'receipts (not an independent validity certificate).\n'
                           '\n'
                           'Research execution records actual command options, upstream product and input\n'
                           'metadata, source SAR file metadata and implementation signature in\n'
                           '`.pystamps-app/state.json`. It reuses only completed matching outputs.\n'
                           '`--rerun` explicitly archives selected old products with unique backup names\n'
                           'before recomputation; stale downstream tasks are not accepted as current.\n'
                           'A project lock prevents concurrent managed research runs. The metadata\n'
                           'fingerprint is not a full content checksum of large SAR files; retain input\n'
                           'files immutably during a run. External standalone results must be run through\n'
                           'the managed workflow or processed using the existing standalone CLI.\n'
                           '\n'
                           '## Validation\n'
                           '\n'
                           'No claim of new scientific accuracy or performance is made. Regression tests\n'
                           'cover configuration validation, actual argument construction, independent\n'
                           'step selection, parameter changes, pending step tracking and research\n'
                           'receipts. Full external StaMPS Golden tests, real GAMMA performance and\n'
                           'independent geodetic validation remain release gates.\n',
 'pystamps/workflow_settings.py': '"""Typed configuration for existing GAMMA preparation and StaMPS '
                                  'parameters."""\n'
                                  'from __future__ import annotations\n'
                                  '\n'
                                  'from dataclasses import asdict, dataclass, field\n'
                                  'import json\n'
                                  'import math\n'
                                  'import os\n'
                                  'from pathlib import Path\n'
                                  'import shutil\n'
                                  'import tempfile\n'
                                  'import uuid\n'
                                  '\n'
                                  '\n'
                                  '@dataclass(frozen=True, slots=True)\n'
                                  'class GammaPrepareConfig:\n'
                                  '    # Defaults exactly reproduce ensure_stage1_dataset before this '
                                  'migration.\n'
                                  "    candidate_source: str = 'rslc_sbas'\n"
                                  '    da_threshold: float = 0.60\n'
                                  '    min_valid_fraction: float = 0.90\n'
                                  '    block_rows: int = 2048\n'
                                  '    mli_is_power: bool = True\n'
                                  '    normalize_per_image: bool = False\n'
                                  '    range_looks: int | None = None\n'
                                  '    azimuth_looks: int | None = None\n'
                                  '    reference_date: str | None = None\n'
                                  '    max_invalid_interferograms: int = 1\n'
                                  '    minimum_patch_candidates: int = 20\n'
                                  '    auto_patch_layout: bool = True\n'
                                  '    patches: dict = field(default_factory=dict)\n'
                                  '    ps_optimization: dict = field(default_factory=dict)\n'
                                  '\n'
                                  '    def __post_init__(self):\n'
                                  "        if self.candidate_source not in {'rslc_sbas', 'mli'}:\n"
                                  "            raise ValueError('gamma_prepare.candidate_source: rslc_sbas "
                                  "or mli')\n"
                                  '        if not math.isfinite(self.da_threshold) or self.da_threshold <= '
                                  '0:\n'
                                  "            raise ValueError('gamma_prepare.da_threshold must be "
                                  "positive')\n"
                                  '        if not 0 < self.min_valid_fraction <= 1:\n'
                                  "            raise ValueError('gamma_prepare.min_valid_fraction must be in "
                                  "(0,1]')\n"
                                  '        for name in '
                                  "('block_rows','range_looks','azimuth_looks','minimum_patch_candidates','max_invalid_interferograms'):\n"
                                  '            v = getattr(self, name)\n'
                                  "            if v is None and name in {'range_looks','azimuth_looks'}:\n"
                                  '                continue\n'
                                  "            minimum = 0 if name == 'max_invalid_interferograms' else 1\n"
                                  '            if type(v) is not int or v < minimum:\n'
                                  "                raise ValueError(f'gamma_prepare.{name} must be an "
                                  "integer >= {minimum}')\n"
                                  '        if type(self.mli_is_power) is not bool or '
                                  'type(self.normalize_per_image) is not bool:\n'
                                  "            raise ValueError('gamma_prepare amplitude switches must be "
                                  "boolean')\n"
                                  '        if type(self.auto_patch_layout) is not bool:\n'
                                  "            raise ValueError('gamma_prepare.auto_patch_layout must be "
                                  "boolean')\n"
                                  '        if not isinstance(self.patches,dict) or not '
                                  'isinstance(self.ps_optimization,dict):\n'
                                  "            raise ValueError('gamma_prepare patches and ps_optimization "
                                  "must be mappings')\n"
                                  '        # Validate before launching any project work; imports are lazy to '
                                  'avoid cycles.\n'
                                  '        if self.patches:\n'
                                  '            from pystamps.prep.gamma_patches import PatchConfig\n'
                                  '            PatchConfig(**self.patches)\n'
                                  '        if self.ps_optimization:\n'
                                  '            from pystamps.prep.gamma_ps_optimization import '
                                  'PSOptimizationConfig\n'
                                  '            PSOptimizationConfig(**self.ps_optimization)\n'
                                  '        if self.reference_date is not None:\n'
                                  '            from datetime import datetime\n'
                                  '            if not isinstance(self.reference_date, str) or '
                                  'len(self.reference_date) != 8:\n'
                                  "                raise ValueError('gamma_prepare.reference_date must be "
                                  "quoted YYYYMMDD')\n"
                                  "            datetime.strptime(self.reference_date, '%Y%m%d')\n"
                                  '\n'
                                  '\n'
                                  '# Earliest consuming compatibility step, type/range or real implemented '
                                  'method.\n'
                                  '# Null means keep the existing parms.mat value (not reset to a new '
                                  'default).\n'
                                  'PARAMETERS = {\n'
                                  "    'filter_grid_size': (2, 'positive'),\n"
                                  "    'clap_win': (2, 'int_positive'),\n"
                                  "    'clap_low_pass_wavelength': (2, 'positive'),\n"
                                  "    'clap_alpha': (2, 'nonnegative'),\n"
                                  "    'clap_beta': (2, 'nonnegative'),\n"
                                  "    'max_topo_err': (2, 'nonnegative'),\n"
                                  "    'gamma_change_convergence': (2, 'positive'),\n"
                                  "    'gamma_max_iterations': (2, 'int_positive'),\n"
                                  "    'select_method': (3, ('PERCENT','DENSITY')),\n"
                                  "    'percent_rand': (3, 'percent'),\n"
                                  "    'density_rand': (3, 'nonnegative'),\n"
                                  "    'gamma_stdev_reject': (3, 'nonnegative'),\n"
                                  "    'weed_standard_dev': (4, 'positive'),\n"
                                  "    'weed_max_noise': (4, 'positive'),\n"
                                  "    'weed_time_win': (4, 'positive'),\n"
                                  "    'weed_zero_elevation': (4, ('y','n')),\n"
                                  "    'weed_neighbours': (4, ('y','n')),\n"
                                  "    'unwrap_method': (6, "
                                  "('3D','3D_NEW','3D_SMALL_DEF','3D_QUICK','3D_NO_DEF','2D')),\n"
                                  "    'unwrap_grid_size': (6, 'positive'),\n"
                                  "    'unwrap_gold_n_win': (6, 'int_positive'),\n"
                                  "    'unwrap_time_win': (6, 'positive'),\n"
                                  "    'unwrap_la_error_flag': (6, ('y','n')),\n"
                                  '    # The SCN selection affects phase selection in Stage 7 as well.\n'
                                  "    'scn_kriging_flag': (7, ('y','n')),\n"
                                  "    'scn_time_win': (8, 'positive'),\n"
                                  "    'scn_wavelength': (8, 'positive'),\n"
                                  '}\n'
                                  '\n'
                                  '# Only execution knobs already consumed by production functions. No '
                                  'arbitrary\n'
                                  '# environment injection, and null leaves the existing environment/default '
                                  'alone.\n'
                                  'TUNING = {\n'
                                  "    'snaphu_workers': ('PYSTAMPS_STAGE6_SNAPHU_WORKERS','workers'),\n"
                                  "    'grid_ifg_batch': ('PYSTAMPS_STAGE6_GRID_IFG_BATCH','int_positive'),\n"
                                  "    'grid_window_batch': "
                                  "('PYSTAMPS_STAGE6_GRID_WINDOW_BATCH','int_positive'),\n"
                                  "    'grid_fft_workers': "
                                  "('PYSTAMPS_STAGE6_GRID_FFT_WORKERS','int_positive'),\n"
                                  "    'grid_outer_workers': "
                                  "('PYSTAMPS_STAGE6_GRID_OUTER_WORKERS','int_positive'),\n"
                                  "    'grid_cpu_fraction': "
                                  "('PYSTAMPS_STAGE6_GRID_CPU_FRACTION','fraction'),\n"
                                  "    'grid_memory_fraction': "
                                  "('PYSTAMPS_STAGE6_GRID_MEMORY_FRACTION','memory_fraction'),\n"
                                  "    'sb_cov_chunk': ('PYSTAMPS_STAGE6_SB_COV_CHUNK','int_positive'),\n"
                                  "    'sb_invert_chunk': "
                                  "('PYSTAMPS_STAGE6_SB_INVERT_CHUNK','int_positive'),\n"
                                  "    'scn_graph_solver': "
                                  "('PYSTAMPS_SCN_KRIG_GRAPH_SOLVER',('auto','amg','jacobi')),\n"
                                  "    'scn_exact_workers': "
                                  "('PYSTAMPS_SCN_KRIG_EXACT_WORKERS','int_positive'),\n"
                                  "    'scn_exact_chunk': ('PYSTAMPS_SCN_KRIG_EXACT_CHUNK','int_positive'),\n"
                                  '}\n'
                                  '\n'
                                  '\n'
                                  'def _validate(v, rule, name):\n'
                                  '    if isinstance(rule, tuple):\n'
                                  '        if v not in rule:\n'
                                  "            raise ValueError(f'{name} must be one of {rule}')\n"
                                  '        return\n'
                                  "    if rule == 'workers' and v == 'auto':\n"
                                  '        return\n'
                                  "    if rule in {'int_positive','workers'}:\n"
                                  '        if type(v) is not int or v < 1:\n'
                                  "            raise ValueError(f'{name} must be a positive integer')\n"
                                  '        return\n'
                                  '    if type(v) not in {int,float} or not math.isfinite(v):\n'
                                  "        raise ValueError(f'{name} must be a finite number')\n"
                                  "    ok = {'positive': v>0, 'nonnegative': v>=0, 'percent': 0<=v<=100,\n"
                                  "          'fraction': 0<v<=1, 'memory_fraction': 0<v<=.95}[rule]\n"
                                  '    if not ok:\n'
                                  "        raise ValueError(f'{name} outside permitted range ({rule})')\n"
                                  '\n'
                                  '\n'
                                  'def validate_settings(values, schema, section):\n'
                                  '    if not isinstance(values, dict):\n'
                                  "        raise ValueError(f'{section} must be a mapping')\n"
                                  '    unknown = set(values) - set(schema)\n'
                                  '    if unknown:\n'
                                  "        raise ValueError(f'unknown {section} options: "
                                  "{sorted(unknown)}')\n"
                                  '    for key,v in values.items():\n'
                                  '        if v is not None:\n'
                                  "            _validate(v, schema[key][1], f'{section}.{key}')\n"
                                  '    return dict(values)\n'
                                  '\n'
                                  '\n'
                                  'def execution_environment(values):\n'
                                  "    values = validate_settings(values, TUNING, 'runtime_tuning')\n"
                                  '    return {TUNING[k][0]: str(v) for k,v in values.items() if v is not '
                                  'None}\n'
                                  '\n'
                                  '\n'
                                  'def prep_signature(config):\n'
                                  '    return asdict(config)\n'
                                  '\n'
                                  '\n'
                                  'def check_prepared(root, config):\n'
                                  '    """Never silently reuse candidates created with different prep '
                                  'settings."""\n'
                                  "    marker = Path(root) / '.pystamps-gamma-prepare.json'\n"
                                  '    if marker.is_file():\n'
                                  "        old = json.loads(marker.read_text(encoding='utf-8'))\n"
                                  '        if old != prep_signature(config):\n'
                                  "            raise ValueError('gamma_prepare changed; use a new work_dir "
                                  "to regenerate Stage 1 safely')\n"
                                  '    elif config != GammaPrepareConfig():\n'
                                  "        raise ValueError('existing Stage-1 data have no preparation "
                                  "signature; use a new work_dir for non-default gamma_prepare')\n"
                                  '\n'
                                  '\n'
                                  'def record_prepared(root, config):\n'
                                  "    path = Path(root) / '.pystamps-gamma-prepare.json'\n"
                                  "    fd, name = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent)\n"
                                  '    try:\n'
                                  "        with os.fdopen(fd,'w',encoding='utf-8') as out:\n"
                                  '            json.dump(prep_signature(config), out, indent=2, '
                                  'sort_keys=True)\n'
                                  "            out.write('\\n')\n"
                                  '        os.replace(name,path)\n'
                                  '    finally:\n'
                                  '        Path(name).unlink(missing_ok=True)\n'
                                  '\n'
                                  '\n'
                                  'def apply_stamps_parameters(root, values, start_step, *, dry_run=False,\n'
                                  '                            gacos_enabled=False, deramp_enabled=False):\n'
                                  '    """Update only explicit supported scalar options in a small MAT-v5 '
                                  'file.\n'
                                  '\n'
                                  '    Compare current values, enforce earliest affected step, preserve all '
                                  'other\n'
                                  '    MATLAB variables and save a backup. Never rewrite a historical HDF5 '
                                  'file.\n'
                                  '    """\n'
                                  '    import numpy as np\n'
                                  '    from scipy.io import loadmat, savemat\n'
                                  "    values = validate_settings(values, PARAMETERS, 'stamps_parameters')\n"
                                  '    requested = {k:v for k,v in values.items() if v is not None}\n'
                                  "    if requested.get('scn_kriging_flag') == 'y' and (gacos_enabled or "
                                  'deramp_enabled):\n'
                                  "        raise ValueError('StaMPS parity kriging requires GACOS and "
                                  "post_unwrap_deramp disabled')\n"
                                  '    if not requested:\n'
                                  '        return {}\n'
                                  "    path = Path(root) / 'parms.mat'\n"
                                  '    # Patch-local parameters would shadow the configured project '
                                  'parameters.\n'
                                  "    shadow=[q for q in Path(root).glob('PATCH_*/parms.mat') if "
                                  'q.resolve()!=path.resolve()]\n'
                                  '    if shadow:\n'
                                  "        raise ValueError(f'patch-local parms.mat shadows project "
                                  "overrides: {shadow[0]}')\n"
                                  '    if not path.is_file():\n'
                                  '        if dry_run and start_step == 1:\n'
                                  '            return requested\n'
                                  "        raise FileNotFoundError(f'no parms.mat: {path}')\n"
                                  '    try:\n'
                                  '        old = loadmat(path, squeeze_me=False, struct_as_record=False)\n'
                                  '    except (ValueError,NotImplementedError) as exc:\n'
                                  "        raise ValueError('parameter overrides require standard MATLAB-v5 "
                                  "parms.mat; no rewrite performed') from exc\n"
                                  '    changed = {}\n'
                                  '    for key,value in requested.items():\n'
                                  '        a = np.asarray(old.get(key, []))\n'
                                  '        if isinstance(value,str):\n'
                                  "            if a.dtype.kind in 'US':\n"
                                  "                current = ''.join(a.astype(str).ravel()).strip()\n"
                                  "            elif a.dtype.kind in 'iu' and a.size:\n"
                                  "                current = ''.join(chr(int(x)) for x in a.ravel() if "
                                  'int(x))\n'
                                  '            else:\n'
                                  '                current = None\n'
                                  '            equal = current == value\n'
                                  '        else:\n'
                                  "            equal = a.size == 1 and a.dtype.kind in 'fiu' and "
                                  'float(a.ravel()[0]) == float(value)\n'
                                  '        if not equal:\n'
                                  '            changed[key] = value\n'
                                  '    if not changed:\n'
                                  '        return {}\n'
                                  '    earliest = min(PARAMETERS[k][0] for k in changed)\n'
                                  '    if start_step > earliest:\n'
                                  "        raise ValueError(f'changed StaMPS parameters {sorted(changed)} "
                                  "require --start-step <= {earliest}')\n"
                                  '    if dry_run:\n'
                                  '        return changed\n'
                                  '    pending = pending_parameter_step(root)\n'
                                  '    _write_pending(root, min(earliest, pending) if pending is not None '
                                  'else earliest)\n'
                                  "    payload = {k:v for k,v in old.items() if not k.startswith('__')}\n"
                                  '    payload.update(changed)\n'
                                  "    backup = path.parent / '.pystamps-config-backups'\n"
                                  '    backup.mkdir(exist_ok=True)\n'
                                  "    shutil.copy2(path,backup/f'parms.{uuid.uuid4().hex}.mat')\n"
                                  '    fd,tmp = '
                                  "tempfile.mkstemp(prefix='parms.',suffix='.tmp',dir=path.parent)\n"
                                  '    os.close(fd)\n'
                                  '    try:\n'
                                  '        '
                                  'savemat(tmp,payload,appendmat=False,long_field_names=True,do_compression=False)\n'
                                  '        os.replace(tmp,path)\n'
                                  '    finally:\n'
                                  '        Path(tmp).unlink(missing_ok=True)\n'
                                  "    print(f'[PARAMETERS] updated {sorted(changed)}; earliest affected "
                                  "step={earliest}',flush=True)\n"
                                  '    return changed\n'
                                  '\n'
                                  '\n'
                                  'def pending_parameter_step(root):\n'
                                  "    marker = Path(root) / '.pystamps-parameter-pending.json'\n"
                                  '    if not marker.is_file():\n'
                                  '        return None\n'
                                  "    step = json.loads(marker.read_text(encoding='utf-8'))['next_step']\n"
                                  '    if type(step) is not int or not 1 <= step <= 8:\n'
                                  "        raise ValueError(f'invalid pending step marker: {marker}')\n"
                                  '    return step\n'
                                  '\n'
                                  '\n'
                                  'def check_pending_parameters(root,start_step,end_step):\n'
                                  '    step = pending_parameter_step(root)\n'
                                  '    if step is not None and end_step >= step and start_step > step:\n'
                                  "        raise ValueError(f'previous parameter changes require step {step} "
                                  "before running step {start_step}')\n"
                                  '\n'
                                  '\n'
                                  'def _write_pending(root,step):\n'
                                  "    path = Path(root) / '.pystamps-parameter-pending.json'\n"
                                  "    fd,name=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)\n"
                                  '    try:\n'
                                  "        with os.fdopen(fd,'w',encoding='utf-8') as out:\n"
                                  "            json.dump({'next_step':step},out); out.write('\\n'); "
                                  'out.flush(); os.fsync(out.fileno())\n'
                                  '        os.replace(name,path)\n'
                                  '    finally: Path(name).unlink(missing_ok=True)\n'
                                  '\n'
                                  '\n'
                                  'def advance_pending_parameters(root,start_step,end_step):\n'
                                  '    """Called only after a successful complete selected compatibility '
                                  'range."""\n'
                                  '    step=pending_parameter_step(root)\n'
                                  '    if step is not None and start_step<=step<=end_step:\n'
                                  '        if end_step>=8:\n'
                                  "            (Path(root)/'.pystamps-parameter-pending.json').unlink()\n"
                                  '        else:\n'
                                  '            _write_pending(root,end_step+1)\n',
 'pystamps/workflows/application.py': '"""MintPy-inspired unified project configuration and named workflow '
                                      'control.\n'
                                      '\n'
                                      'The audited StaMPS path delegates to the existing runner. The three '
                                      'research\n'
                                      'paths use the actual adaptive CLI commands, with explicit '
                                      'prerequisites and\n'
                                      'an atomic per-task receipt. No new numerical approximation is '
                                      'introduced.\n'
                                      '"""\n'
                                      'from __future__ import annotations\n'
                                      '\n'
                                      'import argparse\n'
                                      'from contextlib import contextmanager\n'
                                      'from copy import deepcopy\n'
                                      'from importlib.resources import files\n'
                                      'import hashlib\n'
                                      'import json\n'
                                      'import math\n'
                                      'import os\n'
                                      'from pathlib import Path\n'
                                      'import subprocess\n'
                                      'import sys\n'
                                      'import tempfile\n'
                                      'import time\n'
                                      'import uuid\n'
                                      '\n'
                                      'import yaml\n'
                                      '\n'
                                      'APP_REVISION = 1\n'
                                      'STAMPS = '
                                      "('gamma.prepare','scatterers.coherence','scatterers.select',\n"
                                      "          'scatterers.weed','scatterers.merge','phase.unwrap',\n"
                                      "          'corrections.scla','corrections.scn','products.export')\n"
                                      "CONTROL = 'control.estimate'\n"
                                      "DS = 'ds.link'\n"
                                      "FUSE = 'hybrid.fuse'\n"
                                      "PROFILES = {'stamps-sbas': STAMPS, 'adaptive-psi': (CONTROL,),\n"
                                      "            'ds-link': (DS,), 'hybrid-psds': (CONTROL, DS, FUSE)}\n"
                                      'DEPS = {CONTROL: (), DS: (), FUSE: (CONTROL, DS)}\n'
                                      "SECTIONS = {CONTROL:'control', DS:'ds', FUSE:'hybrid'}\n"
                                      "COMMANDS = {CONTROL:'control-estimate', DS:'ds-link', "
                                      "FUSE:'hybrid-fuse'}\n"
                                      "METHODS = {CONTROL:('ols','huber'), DS:('evd_ks',), "
                                      "FUSE:('multi_anchor',)}\n"
                                      '# CLI option names map one-to-one to actual argparse options. The '
                                      'method is\n'
                                      '# handled separately; there are no inert algorithm switches.\n'
                                      'TASK_OPTIONS = {\n'
                                      '    CONTROL: '
                                      "('cell_m','reference_point_id','reference_epoch','min_coherence',\n"
                                      '              '
                                      "'neighbors','per_cell','max_arc_m','prior_weight','huber_delta','scratch_dir'),\n"
                                      '    DS: '
                                      "('phase_aligned','max_ks','radius','min_samples','reference_epoch','tile_size','backend'),\n"
                                      '    FUSE: '
                                      "('same_geometry','xy_crs','phase_sign','max_anchor_distance_m','max_control_mismatch_rad',\n"
                                      '           '
                                      "'max_anchor_spread_rad','min_dominant_fraction','min_model_score','min_shp','min_score_gap',\n"
                                      '           '
                                      "'neighbors','min_anchors','wavelength_m','phase_to_los_sign'),\n"
                                      '}\n'
                                      'REQUIRED = {\n'
                                      '    CONTROL: '
                                      "('cell_m','reference_point_id','reference_epoch','min_coherence'),\n"
                                      "    DS: ('phase_aligned','max_ks','reference_epoch'),\n"
                                      '    FUSE: '
                                      "('same_geometry','xy_crs','phase_sign','max_anchor_distance_m','max_control_mismatch_rad',\n"
                                      '           '
                                      "'max_anchor_spread_rad','min_dominant_fraction','min_model_score'),\n"
                                      '}\n'
                                      'BASE_SECTIONS = '
                                      "{'paths','runtime','ifg_selection','tolerance','tools','gacos',\n"
                                      '                 '
                                      "'post_unwrap_deramp','postprocess','reference','compat',\n"
                                      '                 '
                                      "'gamma_prepare','stamps_parameters','runtime_tuning','application',\n"
                                      "                 'adaptive_resources','control','ds','hybrid'}\n"
                                      '\n'
                                      '\n'
                                      'class UniqueKeyLoader(yaml.SafeLoader):\n'
                                      '    pass\n'
                                      '\n'
                                      '\n'
                                      'def _unique_mapping(loader,node,deep=False):\n'
                                      '    loader.flatten_mapping(node)\n'
                                      '    result={}\n'
                                      '    for key_node,value_node in node.value:\n'
                                      '        key=loader.construct_object(key_node,deep=deep)\n'
                                      "        if key in result: raise ValueError(f'duplicate YAML option: "
                                      "{key}')\n"
                                      '        result[key]=loader.construct_object(value_node,deep=deep)\n'
                                      '    return result\n'
                                      '\n'
                                      '\n'
                                      'UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,_unique_mapping)\n'
                                      '\n'
                                      '\n'
                                      'def _mapping(x, section):\n'
                                      '    if not isinstance(x,dict):\n'
                                      "        raise ValueError(f'{section} must be a mapping')\n"
                                      '    if any(not isinstance(k,str) for k in x):\n'
                                      "        raise ValueError(f'{section} requires string keys')\n"
                                      '    return x\n'
                                      '\n'
                                      '\n'
                                      'def _merge(default, override):\n'
                                      '    result=deepcopy(default)\n'
                                      '    for key,value in override.items():\n'
                                      '        if key in result and isinstance(result[key],dict) and '
                                      'isinstance(value,dict):\n'
                                      '            result[key]=_merge(result[key],value)\n'
                                      '        else:\n'
                                      '            result[key]=deepcopy(value)\n'
                                      '    return result\n'
                                      '\n'
                                      '\n'
                                      'def load_project_config(path):\n'
                                      '    path=Path(path).expanduser().resolve()\n'
                                      '    '
                                      "defaults=yaml.safe_load(files('pystamps').joinpath('data','production.yaml').read_text(encoding='utf-8'))\n"
                                      '    '
                                      "supplied=_mapping(yaml.load(path.read_text(encoding='utf-8'),Loader=UniqueKeyLoader) "
                                      "or {},'project config')\n"
                                      '    unknown=set(supplied)-BASE_SECTIONS\n'
                                      "    if unknown: raise ValueError(f'unknown configuration sections: "
                                      "{sorted(unknown)}')\n"
                                      '    raw=_merge(defaults,supplied)\n'
                                      '    for section in raw:\n'
                                      '        _mapping(raw[section],section)\n'
                                      "    app=raw['application']\n"
                                      "    if set(app)-{'workflow'}: raise ValueError('unknown application "
                                      "option; step range is selected on the command line')\n"
                                      "    profile=app.get('workflow','stamps-sbas')\n"
                                      "    if profile not in PROFILES: raise ValueError(f'unknown workflow: "
                                      "{profile}')\n"
                                      "    if set(raw['adaptive_resources'])-{'cpu_threads','work_mib'}:\n"
                                      "        raise ValueError('unknown adaptive_resources option')\n"
                                      "    for key in ('cpu_threads','work_mib'):\n"
                                      "        value=raw['adaptive_resources'].get(key)\n"
                                      '        if value is not None and (type(value) is not int or '
                                      'value<1):\n'
                                      "            raise ValueError(f'adaptive_resources.{key} must be a "
                                      "positive integer or null')\n"
                                      '    for task,section in SECTIONS.items():\n'
                                      '        opts=raw[section]\n'
                                      '        if '
                                      "set(opts)-set(TASK_OPTIONS[task])-{'method','input','output'}:\n"
                                      "            raise ValueError(f'unknown {section} options: "
                                      '{sorted(set(opts)-set(TASK_OPTIONS[task])-{"method","input","output"})}\')\n'
                                      "        if opts.get('method') not in METHODS[task]:\n"
                                      "            raise ValueError(f'{section}.method must be one of "
                                      "{METHODS[task]}')\n"
                                      '    from pystamps.config import parse_run_config\n'
                                      '    parse_run_config(raw)\n'
                                      '    if '
                                      "set(raw['paths'])-{'work_dir','data_dir','rslc_dir','diff_dir','mli_dir','dem_dir','rslc_tab','itab'}:\n"
                                      "        raise ValueError('unknown paths option')\n"
                                      '    return raw\n'
                                      '\n'
                                      '\n'
                                      'def select_steps(profile, start=None, end=None, dostep=None, *, '
                                      'export=True):\n'
                                      '    tasks=PROFILES[profile]\n'
                                      "    if profile=='stamps-sbas' and not export:\n"
                                      '        tasks=tasks[:-1]\n'
                                      '    if dostep is not None:\n'
                                      '        if start is not None or end is not None:\n'
                                      "            raise ValueError('--dostep cannot be combined with "
                                      "--start/--end')\n"
                                      '        start=end=dostep\n'
                                      '    try:\n'
                                      '        a=tasks.index(start) if start is not None else 0\n'
                                      '        b=tasks.index(end) if end is not None else len(tasks)-1\n'
                                      '    except ValueError as exc:\n'
                                      "        raise ValueError(f'unknown or disabled step; choose from "
                                      "{tasks}') from exc\n"
                                      "    if a>b: raise ValueError('--start is after --end')\n"
                                      '    return tasks[a:b+1]\n'
                                      '\n'
                                      '\n'
                                      'def _absolute(value, base):\n'
                                      '    if not isinstance(value,str) or not value.strip():\n'
                                      "        raise ValueError('nonempty path string required')\n"
                                      '    p=Path(os.path.expandvars(value)).expanduser()\n'
                                      '    return (base/p).resolve() if not p.is_absolute() else '
                                      'p.resolve()\n'
                                      '\n'
                                      '\n'
                                      'def project_locations(raw, config_path):\n'
                                      '    base=Path(config_path).resolve().parent\n'
                                      "    paths=raw['paths']\n"
                                      "    work=_absolute(paths['work_dir'],base) if paths.get('work_dir') "
                                      'else base\n'
                                      '    # Keep legacy GAMMA path conventions: data_dir is relative to '
                                      'work_dir.\n'
                                      "    data=_absolute(paths['data_dir'],work) if paths.get('data_dir') "
                                      'else work.parent\n'
                                      '    return base,work,data\n'
                                      '\n'
                                      '\n'
                                      'def task_output(raw, task, work):\n'
                                      "    path=_absolute(raw[SECTIONS[task]]['output'],work)\n"
                                      "    if path.suffix.lower() not in {'.h5','.hdf5'}:\n"
                                      "        raise ValueError('research output must have .h5 or .hdf5 "
                                      "suffix')\n"
                                      '    return path\n'
                                      '\n'
                                      '\n'
                                      'def task_args(raw,task,base,work,data):\n'
                                      '    section=SECTIONS[task]; opts=raw[section]\n'
                                      "    missing=[k for k in ('input','output',*REQUIRED[task]) if "
                                      'opts.get(k) is None]\n'
                                      "    if missing: raise ValueError(f'{section}: configure {missing} "
                                      "before running')\n"
                                      "    input_path=_absolute(opts['input'],base)\n"
                                      '    output=task_output(raw,task,work)\n'
                                      "    if output==input_path: raise ValueError('task input and output "
                                      "must be distinct')\n"
                                      '    '
                                      "args=[COMMANDS[task],'--gamma-root',str(data),'--input',str(input_path),'--output',str(output)]\n"
                                      '    inputs=[input_path]\n'
                                      '    if task==CONTROL:\n'
                                      "        args.extend(('--parameter-method',opts['method']))\n"
                                      '    if task==FUSE:\n'
                                      "        for dep,flag in ((CONTROL,'--control'),(DS,'--linked')):\n"
                                      '            p=task_output(raw,dep,work)\n'
                                      "            if p==output: raise ValueError('hybrid output must differ "
                                      "from dependency products')\n"
                                      '            args.extend((flag,str(p))); inputs.append(p)\n'
                                      '    for k in TASK_OPTIONS[task]:\n'
                                      '        v=opts.get(k)\n'
                                      '        if v is None: continue\n'
                                      "        flag='--'+k.replace('_','-')\n"
                                      "        if k in ('phase_aligned','same_geometry'):\n"
                                      "            if v is not True: raise ValueError(f'{section}.{k} must "
                                      "explicitly be true before running')\n"
                                      '            args.append(flag)\n'
                                      '        else:\n'
                                      '            if type(v) not in {str,int,float}: raise '
                                      "ValueError(f'invalid {section}.{k}')\n"
                                      "            if k=='scratch_dir': v=_absolute(v,base)\n"
                                      '            if isinstance(v,float) and not math.isfinite(v): raise '
                                      "ValueError(f'{section}.{k} must be finite or null')\n"
                                      '            args.extend((flag,str(v)))\n'
                                      "    res=raw['adaptive_resources']\n"
                                      "    for k in ('cpu_threads','work_mib'):\n"
                                      '        if res.get(k) is not None:\n'
                                      "            args.extend(('--'+k.replace('_','-'),str(res[k])))\n"
                                      '    return args,inputs,output\n'
                                      '\n'
                                      '\n'
                                      'def _stat(path):\n'
                                      '    p=Path(path).resolve(); s=p.stat()\n'
                                      "    if not p.is_file(): raise ValueError(f'expected input file: "
                                      "{p}')\n"
                                      '    return '
                                      "{'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns,'inode':s.st_ino}\n"
                                      '\n'
                                      '\n'
                                      'def _sha(obj):\n'
                                      '    return '
                                      'hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()\n'
                                      '\n'
                                      '\n'
                                      'def _software_signature():\n'
                                      '    root=Path(__file__).resolve().parents[1]\n'
                                      '    h=hashlib.sha256()\n'
                                      "    for path in sorted(root.rglob('*.py')):\n"
                                      "        if '__pycache__' in path.parts: continue\n"
                                      '        h.update(str(path.relative_to(root)).encode()); '
                                      'h.update(path.read_bytes())\n'
                                      "    for path in sorted((root/'kernels').glob('*.so')):\n"
                                      '        h.update(json.dumps(_stat(path),sort_keys=True).encode())\n'
                                      '    return h.hexdigest()\n'
                                      '\n'
                                      '\n'
                                      'def _project_signature(project):\n'
                                      '    # Metadata fingerprint, not a byte-for-byte hash of multi-TB SAR '
                                      'files.\n'
                                      '    src=project.source\n'
                                      '    p=[src.rslc_tab,src.itab]\n'
                                      '    for a in src.acquisitions:\n'
                                      '        p.extend((a.rslc,a.par,a.mli,a.mli_par))\n'
                                      '    for i in src.interferograms:\n'
                                      '        p.extend((i.diff,i.base,i.diff_par,i.off,i.coherence))\n'
                                      '    paths=sorted({str(Path(x).resolve()) for x in p if x is not '
                                      'None})\n'
                                      '    return _sha([_stat(x) for x in paths])\n'
                                      '\n'
                                      '\n'
                                      'def receipt_matches(record,signature,output):\n'
                                      "    if not record or record.get('status')!='completed' or "
                                      "record.get('signature')!=signature:\n"
                                      '        return False\n'
                                      "    try: return record.get('output')==_stat(output)\n"
                                      '    except (OSError,ValueError): return False\n'
                                      '\n'
                                      '\n'
                                      'def _write_json(path,payload):\n'
                                      '    path=Path(path)\n'
                                      "    fd,name=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)\n"
                                      '    try:\n'
                                      "        with os.fdopen(fd,'w',encoding='utf-8') as f:\n"
                                      '            '
                                      'json.dump(payload,f,indent=2,sort_keys=True,allow_nan=False); '
                                      "f.write('\\n')\n"
                                      '            f.flush(); os.fsync(f.fileno())\n'
                                      '        os.replace(name,path)\n'
                                      '    finally: Path(name).unlink(missing_ok=True)\n'
                                      '\n'
                                      '\n'
                                      '@contextmanager\n'
                                      'def _lock(state_dir):\n'
                                      '    state_dir.mkdir(parents=True,exist_ok=True)\n'
                                      "    path=state_dir/'lock'\n"
                                      '    try: fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)\n'
                                      '    except FileExistsError as exc:\n'
                                      "        raise RuntimeError(f'project application locked: {path}; "
                                      "inspect running process before removing stale lock') from exc\n"
                                      '    try:\n'
                                      "        with os.fdopen(fd,'w') as f: f.write(str(os.getpid())+'\\n')\n"
                                      '        yield\n'
                                      '    finally: path.unlink(missing_ok=True)\n'
                                      '\n'
                                      '\n'
                                      'def _read_state(state_dir):\n'
                                      "    p=state_dir/'state.json'\n"
                                      "    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() "
                                      'else {}\n'
                                      '\n'
                                      '\n'
                                      'def _run(command,cwd,env=None):\n'
                                      "    print('[RUN]', ' '.join(map(str,command)),flush=True)\n"
                                      '    subprocess.run(command,cwd=cwd,env=env,check=True)\n'
                                      '\n'
                                      '\n'
                                      'def _validate_research_argv(argv):\n'
                                      '    # Use the same CLI schema as the actual commands, including '
                                      'required flags.\n'
                                      '    from pystamps.workflows.adaptive_cli import '
                                      'register_adaptive_commands\n'
                                      '    from pystamps.workflows.final_cli import register_final_commands\n'
                                      "    p=argparse.ArgumentParser(prog='pystamps process')\n"
                                      "    sub=p.add_subparsers(dest='command',required=True)\n"
                                      '    register_adaptive_commands(sub); register_final_commands(sub)\n'
                                      '    p.parse_args(argv)\n'
                                      '\n'
                                      '\n'
                                      'def _research(raw, tasks, base, work, data, config_path, *, rerun):\n'
                                      '    from pystamps.io.gamma import import_gamma_project\n'
                                      '    from pystamps.project_paths import resolve_project_paths, '
                                      'export_project_paths\n'
                                      '    work.mkdir(parents=True,exist_ok=True)\n'
                                      "    state_dir=work/'.pystamps-app'\n"
                                      '    with _lock(state_dir):\n'
                                      '        state=_read_state(state_dir)\n'
                                      '        # Resolve component overrides using the same project '
                                      'discovery as production.\n'
                                      '        '
                                      'paths=resolve_project_paths(config_path=config_path,cli_work_dir=work,cli_data_dir=data,cwd=base,strict_gamma=True)\n'
                                      '        export_project_paths(paths)\n'
                                      '        source_sig=_project_signature(import_gamma_project(data))\n'
                                      '        software_sig=_software_signature()\n'
                                      '        env=os.environ.copy()\n'
                                      '        selected=set(tasks)\n'
                                      '        required=set(tasks)\n'
                                      '        if FUSE in selected: required.update(DEPS[FUSE])\n'
                                      '        specs={t:task_args(raw,t,base,work,data) for t in '
                                      '(CONTROL,DS,FUSE) if t in required}\n'
                                      '        outputs=[s[2] for s in specs.values()]\n'
                                      '        if len(set(outputs))!=len(outputs): raise '
                                      "ValueError('research output paths must be unique')\n"
                                      '        primary_inputs={s[1][0] for s in specs.values()}\n'
                                      "        if set(outputs)&primary_inputs: raise ValueError('research "
                                      "outputs must not overwrite NPZ inputs')\n"
                                      '        for t,(argv,inputs,output) in specs.items():\n'
                                      '            _validate_research_argv(argv)\n'
                                      '            if not inputs[0].is_file(): raise '
                                      'FileNotFoundError(inputs[0])\n'
                                      '        def signature(task):\n'
                                      '            argv,inputs,_=specs[task]\n'
                                      '            return '
                                      "_sha({'revision':APP_REVISION,'argv':argv,'source':source_sig,'software':software_sig,'inputs':[_stat(p) "
                                      'for p in inputs]})\n'
                                      '        for task in tasks:\n'
                                      '            for dep in DEPS[task]:\n'
                                      '                if not '
                                      'receipt_matches(state.get(dep),signature(dep),specs[dep][2]):\n'
                                      "                    raise RuntimeError(f'{task} requires current "
                                      "{dep}; run that step first (or rerun the range)')\n"
                                      '            argv,inputs,output=specs[task]\n'
                                      '            sig=signature(task)\n'
                                      '            if not rerun and '
                                      'receipt_matches(state.get(task),sig,output):\n'
                                      "                print(f'[SKIP_CURRENT] {task}',flush=True); continue\n"
                                      '            if output.exists():\n'
                                      '                if not rerun:\n'
                                      "                    raise RuntimeError(f'stale or unmanaged {output}; "
                                      "use --rerun to archive and regenerate, or a new output path')\n"
                                      '                '
                                      "archive=output.with_name(output.name+'.bak.'+uuid.uuid4().hex[:12])\n"
                                      "                output.rename(archive); print(f'[ARCHIVE] "
                                      "{archive}',flush=True)\n"
                                      '            output.parent.mkdir(parents=True,exist_ok=True)\n'
                                      '            started=time.monotonic()\n'
                                      '            '
                                      "state[task]={'status':'running','signature':sig,'output_path':str(output)}\n"
                                      "            _write_json(state_dir/'state.json',state)\n"
                                      '            try:\n'
                                      '                '
                                      "_run([sys.executable,'-m','pystamps.cli',*argv],base,env)\n"
                                      '                '
                                      "state[task]={'status':'completed','signature':sig,'output':_stat(output),'seconds':time.monotonic()-started}\n"
                                      '            except BaseException:\n'
                                      "                state[task]['status']='failed'; raise\n"
                                      '            finally:\n'
                                      "                _write_json(state_dir/'state.json',state)\n"
                                      '    return 0\n'
                                      '\n'
                                      '\n'
                                      'def _stamps(raw,tasks,base,work,data):\n'
                                      '    # One contiguous legacy run retains its native dispatch and '
                                      'provenance.\n'
                                      '    from pystamps.config import load_config\n'
                                      "    if raw['runtime'].get('backend')=='native':\n"
                                      "        raise ValueError('managed stamps-sbas requires Python "
                                      'orchestration (runtime.backend=auto/threads/processes/gpu); native '
                                      "kernels remain selectable')\n"
                                      '    legacy=[STAMPS.index(t)+1 for t in tasks if '
                                      "t!='products.export']\n"
                                      '    run_raw=deepcopy(raw)\n'
                                      "    export='products.export' in tasks\n"
                                      "    run_raw['postprocess']['enabled']=False  # independent named "
                                      'export below\n'
                                      "    with tempfile.TemporaryDirectory(prefix='pystamps-config-') as "
                                      'tmp:\n'
                                      "        effective=Path(tmp)/'effective.yaml'\n"
                                      '        '
                                      "effective.write_text(yaml.safe_dump(run_raw,sort_keys=False),encoding='utf-8')\n"
                                      '        run_config=load_config(effective)  # validate all native '
                                      'production settings before run\n'
                                      '        if legacy:\n'
                                      '            '
                                      "_run([sys.executable,'-m','pystamps.cli','--config',str(effective),'run',\n"
                                      '                  '
                                      "'--dataset',str(work),'--data-dir',str(data),'--start-step',str(legacy[0]),'--end-step',str(legacy[-1])],base)\n"
                                      '        if export:\n'
                                      '            from pystamps.pipeline.postprocess_runner import '
                                      'run_engineering_postprocess\n'
                                      '            for name in '
                                      "('ps2.mat','phuw2.mat','scla2.mat','scn2.mat'):\n"
                                      '                if not (work/name).is_file(): raise '
                                      'FileNotFoundError(work/name)\n'
                                      '            from pystamps.workflow_settings import '
                                      'check_pending_parameters,apply_stamps_parameters,check_prepared\n'
                                      '            check_pending_parameters(work,9,9)\n'
                                      '            check_prepared(work,run_config.gamma_prepare)\n'
                                      '            '
                                      'apply_stamps_parameters(work,run_config.stamps_parameters,9,dry_run=True,\n'
                                      '                '
                                      'gacos_enabled=run_config.gacos.enabled,deramp_enabled=run_config.post_unwrap_deramp.enabled)\n'
                                      '            run_engineering_postprocess(work,run_config.postprocess)\n'
                                      '    return 0\n'
                                      '\n'
                                      '\n'
                                      'def register_application_commands(subparsers):\n'
                                      "    p=subparsers.add_parser('process',help='Run a configured named "
                                      "workflow (MintPy-style step selection)')\n"
                                      "    p.add_argument('template',nargs='?',default='pystamps.yaml')\n"
                                      "    p.add_argument('--start'); p.add_argument('--end'); "
                                      "p.add_argument('--dostep')\n"
                                      '    mode=p.add_mutually_exclusive_group()\n'
                                      "    mode.add_argument('--plan',action='store_true',help='Print "
                                      "resolved task plan; do not touch project data')\n"
                                      "    mode.add_argument('--status',action='store_true',help='Print last "
                                      "research receipts or legacy production status')\n"
                                      "    mode.add_argument('--show-config',action='store_true',help='Print "
                                      "merged effective YAML configuration')\n"
                                      "    p.add_argument('--rerun',action='store_true',help='Research only: "
                                      "archive selected existing products, then recompute')\n"
                                      '\n'
                                      '\n'
                                      'def run_application_command(args):\n'
                                      '    config_path=Path(args.template).expanduser().resolve()\n'
                                      '    raw=load_project_config(config_path)\n'
                                      "    profile=raw['application']['workflow']\n"
                                      '    '
                                      "tasks=select_steps(profile,args.start,args.end,args.dostep,export=raw['postprocess']['enabled'])\n"
                                      '    base,work,data=project_locations(raw,config_path)\n'
                                      '    if args.show_config:\n'
                                      "        print(yaml.safe_dump(raw,sort_keys=False),end=''); return 0\n"
                                      '    if args.plan:\n'
                                      '        # Plan remains useful even before users supply experimental '
                                      'input NPZs.\n'
                                      '        '
                                      "out={'workflow':profile,'work_dir':str(work),'data_dir':str(data),'tasks':[]}\n"
                                      '        for task in tasks:\n'
                                      "            if profile=='stamps-sbas':\n"
                                      '                '
                                      "methods={'gamma.prepare':raw['gamma_prepare']['candidate_source'], "
                                      "'scatterers.coherence':raw['runtime']['stage2_kernel_backend'], "
                                      "'scatterers.select':raw['stamps_parameters'].get('select_method') or "
                                      "'existing/default', "
                                      "'phase.unwrap':raw['stamps_parameters'].get('unwrap_method') or "
                                      "'existing/default', 'corrections.scla':'StaMPS L2', "
                                      "'corrections.scn':{'y':'kriging','n':'stamps_filter'}.get(raw['stamps_parameters'].get('scn_kriging_flag'),'existing/default')}\n"
                                      "                out['tasks'].append({'task':task,'legacy_step':None "
                                      "if task=='products.export' else "
                                      "STAMPS.index(task)+1,'method':methods.get(task,'existing production "
                                      "algorithm')})\n"
                                      '            else:\n'
                                      '                opts=raw[SECTIONS[task]]\n'
                                      '                '
                                      "out['tasks'].append({'task':task,'method':opts['method'],'depends_on':DEPS[task],\n"
                                      '                  '
                                      "'output':str(task_output(raw,task,work)),'missing':[k for k in "
                                      "('input',*REQUIRED[task]) if opts.get(k) is None or (k in "
                                      "('phase_aligned','same_geometry') and opts.get(k) is not True)]})\n"
                                      '        print(json.dumps(out,indent=2)); return 0\n'
                                      '    if args.status:\n'
                                      "        if profile=='stamps-sbas':\n"
                                      '            '
                                      "_run([sys.executable,'-m','pystamps.cli','--config',str(config_path),'status','--dataset',str(work)],base)\n"
                                      '        else:\n'
                                      '            '
                                      "print(json.dumps({'workflow':profile,'last_receipts':_read_state(work/'.pystamps-app')},indent=2))\n"
                                      '        return 0\n'
                                      "    if profile=='stamps-sbas':\n"
                                      "        if args.rerun: raise ValueError('legacy production reuses "
                                      "provenance; select affected start step or use a new work_dir')\n"
                                      '        return _stamps(raw,tasks,base,work,data)\n'
                                      '    return '
                                      '_research(raw,tasks,base,work,data,config_path,rerun=args.rerun)\n',
 'tests/test_v2_application.py': 'import json\n'
                                 'from pathlib import Path\n'
                                 'import numpy as np\n'
                                 'import pytest\n'
                                 'from scipy.io import savemat,loadmat\n'
                                 '\n'
                                 'from pystamps.workflow_settings import '
                                 '(GammaPrepareConfig,check_prepared,record_prepared,\n'
                                 '    '
                                 'apply_stamps_parameters,check_pending_parameters,advance_pending_parameters,pending_parameter_step,\n'
                                 '    execution_environment)\n'
                                 'from pystamps.workflows.application import '
                                 '(load_project_config,select_steps,task_args,\n'
                                 '    receipt_matches,_stat,_sha,_validate_research_argv,project_locations,\n'
                                 '    CONTROL,DS,FUSE,STAMPS)\n'
                                 '\n'
                                 '\n'
                                 'def test_template_defaults_and_steps(tmp_path):\n'
                                 "    p=tmp_path/'project.yaml'; p.write_text('application:\\n  workflow: "
                                 "stamps-sbas\\n')\n"
                                 '    raw=load_project_config(p)\n'
                                 "    assert raw['gamma_prepare']['da_threshold']==0.60\n"
                                 "    assert raw['runtime']['stage2_kernel_backend']=='native'\n"
                                 '    assert '
                                 "select_steps('stamps-sbas',dostep='phase.unwrap')==('phase.unwrap',)\n"
                                 "    assert select_steps('stamps-sbas',end='scatterers.merge')==STAMPS[:5]\n"
                                 "    assert select_steps('stamps-sbas',export=False)==STAMPS[:-1]\n"
                                 "    assert select_steps('hybrid-psds')==(CONTROL,DS,FUSE)\n"
                                 "    assert select_steps('hybrid-psds',start=DS)==(DS,FUSE)\n"
                                 '    with pytest.raises(ValueError): '
                                 "select_steps('hybrid-psds',start=FUSE,end=CONTROL)\n"
                                 '    with pytest.raises(ValueError): '
                                 "select_steps('stamps-sbas',start='phase.unwrap',dostep='phase.unwrap')\n"
                                 '    with pytest.raises(ValueError): '
                                 "select_steps('stamps-sbas',dostep='products.export',export=False)\n"
                                 '\n'
                                 '\n'
                                 "@pytest.mark.parametrize('content',[\n"
                                 "    'control:\\n  method: lambda\\n',\n"
                                 "    'ds:\\n  method: emi\\n',\n"
                                 "    'stamps_parameters:\\n  unwrap_method: made-up\\n',\n"
                                 "    'gamma_prepare:\\n  da_threshold: 0\\n',\n"
                                 '    \'stamps_parameters:\\n  scn_kriging_flag: "y"\\ngacos:\\n  enabled: '
                                 "true\\n',\n"
                                 "    'runtime_tuning:\\n  grid_memory_fraction: 1.0\\n',\n"
                                 "    'paths:\\n  typo_path: abc\\n',\n"
                                 "    'application:\\n  workflow: stamps-sbas\\n  workflow: "
                                 "hybrid-psds\\n',\n"
                                 '])\n'
                                 'def test_invalid_config(tmp_path,content):\n'
                                 "    p=tmp_path/'project.yaml';p.write_text(content)\n"
                                 '    with pytest.raises((ValueError,TypeError)):load_project_config(p)\n'
                                 '\n'
                                 '\n'
                                 'def test_gamma_preparation_signature(tmp_path):\n'
                                 '    default=GammaPrepareConfig()\n'
                                 '    custom=GammaPrepareConfig(da_threshold=.45)\n'
                                 '    check_prepared(tmp_path,default)\n'
                                 "    with pytest.raises(ValueError,match='no preparation "
                                 "signature'):check_prepared(tmp_path,custom)\n"
                                 '    record_prepared(tmp_path,custom)\n'
                                 '    check_prepared(tmp_path,custom)\n'
                                 '    with '
                                 "pytest.raises(ValueError,match='changed'):check_prepared(tmp_path,default)\n"
                                 '\n'
                                 '\n'
                                 'def test_scalar_parameters_and_pending(tmp_path):\n'
                                 "    p=tmp_path/'parms.mat'\n"
                                 '    '
                                 "savemat(p,{'unwrap_method':'3D_QUICK','scn_kriging_flag':'n','unused':np.arange(6).reshape(2,3)})\n"
                                 '    old=p.read_bytes()\n'
                                 '    with '
                                 "pytest.raises(ValueError,match='start-step'):apply_stamps_parameters(tmp_path,{'unwrap_method':'3D'},7)\n"
                                 '    assert p.read_bytes()==old and pending_parameter_step(tmp_path) is '
                                 'None\n'
                                 '    assert '
                                 "apply_stamps_parameters(tmp_path,{'unwrap_method':'3D'},6,dry_run=True)=={'unwrap_method':'3D'}\n"
                                 '    assert p.read_bytes()==old\n'
                                 '    assert '
                                 "apply_stamps_parameters(tmp_path,{'unwrap_method':'3D'},6)=={'unwrap_method':'3D'}\n"
                                 "    assert loadmat(p)['unwrap_method'][0]=='3D'\n"
                                 '    '
                                 "np.testing.assert_array_equal(loadmat(p)['unused'],np.arange(6).reshape(2,3))\n"
                                 '    assert pending_parameter_step(tmp_path)==6\n'
                                 '    assert '
                                 "len(list((tmp_path/'.pystamps-config-backups').glob('*.mat')))==1\n"
                                 "    assert apply_stamps_parameters(tmp_path,{'unwrap_method':'3D'},6)=={}\n"
                                 '    check_pending_parameters(tmp_path,6,6)\n'
                                 "    with pytest.raises(ValueError,match='step "
                                 "6'):check_pending_parameters(tmp_path,8,8)\n"
                                 '    advance_pending_parameters(tmp_path,6,6)\n'
                                 '    assert pending_parameter_step(tmp_path)==7\n'
                                 "    with pytest.raises(ValueError,match='step "
                                 "7'):check_pending_parameters(tmp_path,9,9)\n"
                                 '    advance_pending_parameters(tmp_path,7,8)\n'
                                 '    assert pending_parameter_step(tmp_path) is None\n'
                                 '\n'
                                 '\n'
                                 'def test_scn_incompatibility_and_execution_knobs(tmp_path):\n'
                                 '    with '
                                 "pytest.raises(ValueError,match='kriging'):apply_stamps_parameters(tmp_path,{'scn_kriging_flag':'y'},7,gacos_enabled=True)\n"
                                 '    assert '
                                 "execution_environment({'snaphu_workers':'auto','scn_graph_solver':'amg','grid_ifg_batch':4,'sb_invert_chunk':None})=={\n"
                                 '        '
                                 "'PYSTAMPS_STAGE6_SNAPHU_WORKERS':'auto','PYSTAMPS_SCN_KRIG_GRAPH_SOLVER':'amg','PYSTAMPS_STAGE6_GRID_IFG_BATCH':'4'}\n"
                                 '\n'
                                 '\n'
                                 'def test_actual_adaptive_cli_args(tmp_path):\n'
                                 "    p=tmp_path/'project.yaml'\n"
                                 "    p.write_text('''application: {workflow: hybrid-psds}\n"
                                 'paths: {work_dir: work, data_dir: ../gamma}\n'
                                 'control: {method: huber, input: control.npz, cell_m: 1000, '
                                 'reference_point_id: 0, reference_epoch: 0, min_coherence: 0.75}\n'
                                 'ds: {input: ds.npz, phase_aligned: true, max_ks: 0.2, reference_epoch: 0, '
                                 'backend: native}\n'
                                 "hybrid: {input: hybrid.npz, same_geometry: true, xy_crs: 'EPSG:32650', "
                                 'phase_sign: -1, max_anchor_distance_m: 5000, max_control_mismatch_rad: '
                                 '0.3, max_anchor_spread_rad: 0.6, min_dominant_fraction: 0.3, '
                                 'min_model_score: 0.8}\n'
                                 "''')\n"
                                 '    raw=load_project_config(p); base,work,data=project_locations(raw,p)\n'
                                 "    assert work==tmp_path/'work' and data==tmp_path/'gamma'\n"
                                 '    for task in (CONTROL,DS,FUSE):\n'
                                 '        argv,inputs,out=task_args(raw,task,base,work,data)\n'
                                 '        _validate_research_argv(argv)\n'
                                 "        assert argv[0] in ('control-estimate','ds-link','hybrid-fuse')\n"
                                 "        assert out.parent==work/'research'\n"
                                 '        if task==CONTROL: assert '
                                 "argv[argv.index('--parameter-method')+1]=='huber'\n"
                                 '        if task==FUSE: assert len(inputs)==3 and '
                                 "inputs[1]==work/'research/control.h5'\n"
                                 "    raw['ds']['phase_aligned']=False\n"
                                 '    with '
                                 "pytest.raises(ValueError,match='explicitly'):task_args(raw,DS,base,work,data)\n"
                                 '\n'
                                 '\n'
                                 'def test_receipt_not_reused_after_input_or_output_change(tmp_path):\n'
                                 "    p=tmp_path/'product.h5';p.write_bytes(b'old')\n"
                                 "    inp=tmp_path/'input.npz';inp.write_bytes(b'input')\n"
                                 '    sig=_sha(_stat(inp)); '
                                 "record={'status':'completed','signature':sig,'output':_stat(p)}\n"
                                 '    assert receipt_matches(record,sig,p)\n'
                                 "    inp.write_bytes(b'new input')\n"
                                 '    assert not receipt_matches(record,_sha(_stat(inp)),p)\n'
                                 "    p.write_bytes(b'new product')\n"
                                 '    assert not receipt_matches(record,sig,p)\n'
                                 '\n'
                                 '\n'
                                 'def '
                                 'test_research_dependency_receipts_and_explicit_rerun(tmp_path,monkeypatch):\n'
                                 '    # Run the real orchestrator with fake immutable source metadata and '
                                 'an\n'
                                 '    # isolated command executor; scientific kernels have their own tests.\n'
                                 '    from types import SimpleNamespace\n'
                                 '    from pystamps.workflows import application as app\n'
                                 '    from pystamps import project_paths\n'
                                 '    import pystamps.io.gamma as gamma\n'
                                 "    cfg=tmp_path/'project.yaml'\n"
                                 "    cfg.write_text('''application: {workflow: hybrid-psds}\n"
                                 'paths: {work_dir: work, data_dir: ../gamma}\n'
                                 'control: {input: c.npz, cell_m: 1000, reference_point_id: 0, '
                                 'reference_epoch: 0, min_coherence: 0.8}\n'
                                 'ds: {input: d.npz, phase_aligned: true, max_ks: 0.2, reference_epoch: 0}\n'
                                 "hybrid: {input: h.npz, same_geometry: true, xy_crs: 'EPSG:32650', "
                                 'phase_sign: -1, max_anchor_distance_m: 5000, max_control_mismatch_rad: '
                                 '0.3, max_anchor_spread_rad: 0.6, min_dominant_fraction: 0.3, '
                                 'min_model_score: 0.8}\n'
                                 "''')\n"
                                 "    for x in ('c.npz','d.npz','h.npz','tab','itab'):\n"
                                 '        (tmp_path/x).write_bytes(x.encode())\n'
                                 '    '
                                 "project=SimpleNamespace(source=SimpleNamespace(rslc_tab=tmp_path/'tab',itab=tmp_path/'itab',acquisitions=(),interferograms=()))\n"
                                 "    monkeypatch.setattr(project_paths,'resolve_project_paths',lambda "
                                 '**kw:None)\n'
                                 "    monkeypatch.setattr(project_paths,'export_project_paths',lambda "
                                 'p:None)\n'
                                 "    monkeypatch.setattr(gamma,'import_gamma_project',lambda p:project)\n"
                                 "    monkeypatch.setattr(app,'_software_signature',lambda:'same-code')\n"
                                 '    executed=[]\n'
                                 '    def run(argv,cwd,env=None):\n'
                                 '        '
                                 "executed.append(argv[3]);out=Path(argv[argv.index('--output')+1]);out.write_bytes(argv[3].encode())\n"
                                 "    monkeypatch.setattr(app,'_run',run)\n"
                                 '    '
                                 'raw=load_project_config(cfg);base,work,data=project_locations(raw,cfg)\n'
                                 "    with pytest.raises(RuntimeError,match='requires current'):\n"
                                 '        app._research(raw,(FUSE,),base,work,data,cfg,rerun=False)\n'
                                 '    app._research(raw,(CONTROL,DS,FUSE),base,work,data,cfg,rerun=False)\n'
                                 "    assert executed==['control-estimate','ds-link','hybrid-fuse']\n"
                                 '    app._research(raw,(CONTROL,DS,FUSE),base,work,data,cfg,rerun=False)\n'
                                 '    assert len(executed)==3\n'
                                 "    raw['control']['min_coherence']=.85\n"
                                 "    with pytest.raises(RuntimeError,match='requires current'):\n"
                                 '        app._research(raw,(FUSE,),base,work,data,cfg,rerun=False)\n'
                                 "    with pytest.raises(RuntimeError,match='stale or unmanaged'):\n"
                                 '        app._research(raw,(CONTROL,),base,work,data,cfg,rerun=False)\n'
                                 '    app._research(raw,(CONTROL,),base,work,data,cfg,rerun=True)\n'
                                 "    assert len(list((work/'research').glob('control.h5.bak.*')))==1\n"
                                 '    app._research(raw,(FUSE,),base,work,data,cfg,rerun=True)\n'
                                 "    assert executed[-2:]==['control-estimate','hybrid-fuse']\n"
                                 "    assert len(list((work/'research').glob('hybrid.h5.bak.*')))==1\n"
                                 "    assert not (work/'.pystamps-app/lock').exists()\n"}
TEMPLATE_APPEND = "\n# ============================================================\n# Unified application (MintPy-inspired). All original production\n# sections above remain active. `pystamps process` merges the\n# packaged defaults with this project template. No silent method\n# substitution. Use --plan or --show-config before running.\n# ============================================================\napplication:\n  # stamps-sbas | adaptive-psi | ds-link | hybrid-psds\n  workflow: stamps-sbas\n\n# Candidate preparation. These defaults match the previous automatic\n# GAMMA preparation. Changing them on an already prepared dataset requires\n# a separate work_dir (the old candidate set must not be silently reused).\ngamma_prepare:\n  candidate_source: rslc_sbas  # rslc_sbas | mli\n  da_threshold: 0.60\n  min_valid_fraction: 0.90\n  # The following three options are consumed by the MLI candidate path.\n  # RSLC-SB memory/parallelism is controlled by runtime.stage1_* above.\n  block_rows: 2048\n  mli_is_power: true\n  normalize_per_image: false\n  range_looks: null       # auto from GAMMA geometry\n  azimuth_looks: null     # auto from GAMMA geometry\n  reference_date: null    # auto, or quoted 'YYYYMMDD'\n  max_invalid_interferograms: 1\n  minimum_patch_candidates: 20\n  auto_patch_layout: true\n  # {} preserves the original PatchConfig defaults. Example:\n  # patches: {range_patches: 4, azimuth_patches: 4, range_overlap: 50, azimuth_overlap: 50}\n  patches: {}\n  # {} preserves PSOptimizationConfig defaults, including enabled=false.\n  # Optional engineering spatial thinning, e.g.\n  # ps_optimization: {enabled: true, cell_rows: 32, cell_cols: 32, max_candidates_per_cell: 32, global_max_candidates: 1000000, target_candidates_per_patch: 25000}\n  ps_optimization: {}\n\n# Scientific parameter overrides for the compatibility pipeline.\n# null = leave current parms.mat value unchanged (on a fresh project,\n# retain its established production default). Quote string flags 'y'/'n'.\n# Changing a parameter requires running from its earliest consuming step\n# and completing downstream steps before products.export.\nstamps_parameters:\n  # scatterers.coherence (step 2)\n  filter_grid_size: null          # metres; new project default 50\n  clap_win: null                  # samples; default 32\n  clap_low_pass_wavelength: null  # metres; default 800\n  clap_alpha: null                # default 1.0\n  clap_beta: null                 # default 0.3\n  max_topo_err: null              # metres; default 15\n  gamma_change_convergence: null  # default 1.0e-4\n  gamma_max_iterations: null      # default 25\n  # scatterers.select (step 3)\n  select_method: null             # PERCENT | DENSITY; default PERCENT\n  percent_rand: null              # default 1.0\n  density_rand: null              # default 2.0\n  gamma_stdev_reject: null        # default 0.0\n  # scatterers.weed (step 4)\n  weed_standard_dev: null         # radians; default 1.0\n  weed_max_noise: null            # radians; null retains infinity default\n  weed_time_win: null             # days; default 730\n  weed_zero_elevation: null       # 'y' | 'n'\n  weed_neighbours: null           # 'y' | 'n'\n  # phase.unwrap (step 6)\n  unwrap_method: null             # 3D | 3D_NEW | 3D_SMALL_DEF | 3D_QUICK | 3D_NO_DEF | 2D\n  unwrap_grid_size: null          # metres; default 200\n  unwrap_gold_n_win: null          # samples; default 32\n  unwrap_time_win: null           # days; default 730\n  unwrap_la_error_flag: null      # 'y' | 'n'\n  # corrections.scla and corrections.scn (steps 7 and 8)\n  # 'y' = exact StaMPS-parity kriging; GACOS and post_unwrap_deramp must be disabled.\n  # 'n' = existing non-kriging SCN filter. null = preserve historical selection.\n  scn_kriging_flag: null\n  scn_time_win: null              # days; default 365\n  scn_wavelength: null            # metres; default 100\n\n# Extra execution knobs; null preserves current environment or kernel default.\n# These are actual controls in phase.sbas and atmosphere.kriging_workflow.\nruntime_tuning:\n  snaphu_workers: null             # auto | positive integer; RAM guard remains active\n  grid_ifg_batch: null\n  grid_window_batch: null\n  grid_fft_workers: null\n  grid_outer_workers: null\n  grid_cpu_fraction: null\n  grid_memory_fraction: null      # (0, 0.95]\n  sb_cov_chunk: null\n  sb_invert_chunk: null\n  scn_graph_solver: null          # auto | amg | jacobi\n  scn_exact_workers: null\n  scn_exact_chunk: null\n\n# Research workflows. Explicit physical inputs and references are mandatory.\n# NPZ inputs are relative to the template directory; output paths relative to\n# paths.work_dir. A null mandatory scientific parameter blocks execution.\nadaptive_resources:\n  cpu_threads: null                # available CPUs\n  work_mib: 1024                   # bounded working-array budget, not peak RSS\n\ncontrol:\n  method: ols                      # ols | huber (requires NPZ parameter_scales)\n  input: null                      # NPZ: rows, cols, xy_m, quality, dates, ifg_pairs, design, candidates\n  output: research/control.h5\n  cell_m: null\n  reference_point_id: null         # zero-based\n  reference_epoch: null            # zero-based\n  min_coherence: null\n  neighbors: 6\n  per_cell: 4\n  max_arc_m: null                  # use original CLI default (no distance cap)\n  prior_weight: 0.05\n  huber_delta: 1.5\n  scratch_dir: null\n\nds:\n  method: evd_ks                   # implemented: KS selection + EVD only\n  input: null                      # NPZ: rows, cols, dates; optional amplitude_scale\n  output: research/ds_linked.h5\n  phase_aligned: false             # explicitly confirm calibrated, phase-aligned RSLCs\n  max_ks: null                     # effect-size threshold, not a significance level\n  radius: 3\n  min_samples: 8\n  reference_epoch: null\n  tile_size: 128\n  backend: auto                    # auto | python | native (KS kernel)\n\nhybrid:\n  method: multi_anchor             # implemented: multi-control anchor method\n  input: null                      # NPZ: rows, cols, xy_m, dates, acquisition_design, candidates\n  output: research/hybrid.h5\n  same_geometry: false             # explicitly confirm same radar grid and phase preprocessing\n  xy_crs: null                     # projected metric CRS, e.g. 'EPSG:32650' where appropriate\n  phase_sign: null                 # -1 | 1 maps RSLC phase to GAMMA DIFF sign\n  max_anchor_distance_m: null\n  max_control_mismatch_rad: null\n  max_anchor_spread_rad: null\n  min_dominant_fraction: null\n  min_model_score: null\n  min_shp: 8\n  min_score_gap: 0\n  neighbors: 4\n  min_anchors: 2\n  wavelength_m: null               # optional LOS-equivalent conversion; not corrected displacement\n  phase_to_los_sign: null          # -1 | 1, must accompany wavelength_m\n"


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def dirty_paths():
    raw=subprocess.check_output(['git','status','--porcelain=v1','-z','--untracked-files=all'])
    paths=set()
    for entry in raw.decode().split('\0'):
        if not entry: continue
        if 'R' in entry[:2] or 'C' in entry[:2]:
            raise RuntimeError('unexpected staged rename or copy; inspect git status')
        paths.add(entry[3:])
    return paths


def replace_once(src,old,new,path):
    if src.count(old)!=1: raise RuntimeError(f'anchor mismatch: {path}: {old[:120]}')
    return src.replace(old,new,1)


def patch_config(src):
    path='pystamps/config.py'
    src=replace_once(src,'import yaml\n','''import yaml

from pystamps.workflow_settings import GammaPrepareConfig, PARAMETERS, TUNING, validate_settings
''',path)
    src=replace_once(src,'    compat: CompatibilityConfig = field(default_factory=CompatibilityConfig)\n','''    compat: CompatibilityConfig = field(default_factory=CompatibilityConfig)
    gamma_prepare: GammaPrepareConfig = field(default_factory=GammaPrepareConfig)
    stamps_parameters: dict[str, Any] = field(default_factory=dict)
    runtime_tuning: dict[str, Any] = field(default_factory=dict)
''',path)
    src=replace_once(src,'    runtime_payload = _as_dict(raw, "runtime")\n','''    return parse_run_config(raw)


def parse_run_config(raw: dict[str, Any]) -> RunConfig:
    runtime_payload = _as_dict(raw, "runtime")
''',path)
    src=replace_once(src,'    compat = CompatibilityConfig(**_as_dict(raw, "compat"))\n','''    compat = CompatibilityConfig(**_as_dict(raw, "compat"))
    gamma_prepare = GammaPrepareConfig(**_as_dict(raw, "gamma_prepare"))
    stamps_parameters = validate_settings(_as_dict(raw, "stamps_parameters"), PARAMETERS, "stamps_parameters")
    runtime_tuning = validate_settings(_as_dict(raw, "runtime_tuning"), TUNING, "runtime_tuning")
    if stamps_parameters.get("scn_kriging_flag") == "y" and (gacos.enabled or post_unwrap_deramp.enabled):
        raise ConfigError("StaMPS parity kriging requires GACOS and post_unwrap_deramp disabled")
''',path)
    src=replace_once(src,'        compat=compat,\n','''        compat=compat,
        gamma_prepare=gamma_prepare,
        stamps_parameters=stamps_parameters,
        runtime_tuning=runtime_tuning,
''',path)
    return src


def patch_stamps(src):
    path='pystamps/workflows/stamps.py'
    src=replace_once(src,'''    dataset = discover_dataset(context.dataset_root)

    if context.start_step > 1:
        return dataset

    if _stage1_dataset_complete(dataset):
''','''    from pystamps.workflow_settings import check_prepared, record_prepared
    dataset = discover_dataset(context.dataset_root)
    prepare = context.run_config.gamma_prepare
    complete = _stage1_dataset_complete(dataset)
    if complete or (context.dataset_root / ".pystamps-gamma-prepare.json").is_file():
        check_prepared(context.dataset_root, prepare)
    if context.start_step > 1:
        return dataset

    if complete:
''',path)
    src=replace_once(src,'''    ref = context.run_config.reference
    cfg = GammaStage1Config(
        candidate=CandidateConfig(
            da_threshold=0.60,
            min_valid_fraction=0.90,
            block_rows=2048,
            mli_is_power=True,
            normalize_per_image=False,
        ),
        candidate_source="rslc_sbas",
''','''    from pystamps.prep.gamma_patches import PatchConfig
    from pystamps.prep.gamma_ps_optimization import PSOptimizationConfig
    ref = context.run_config.reference
    cfg = GammaStage1Config(
        candidate=CandidateConfig(
            da_threshold=prepare.da_threshold,
            min_valid_fraction=prepare.min_valid_fraction,
            block_rows=prepare.block_rows,
            mli_is_power=prepare.mli_is_power,
            normalize_per_image=prepare.normalize_per_image,
        ),
        candidate_source=prepare.candidate_source,
        reference_date=prepare.reference_date,
        patches=PatchConfig(**prepare.patches),
        ps_optimization=PSOptimizationConfig(**prepare.ps_optimization),
        auto_patch_layout=prepare.auto_patch_layout,
        max_invalid_interferograms=prepare.max_invalid_interferograms,
        minimum_patch_candidates=prepare.minimum_patch_candidates,
''',path)
    src=replace_once(src,'''        range_looks=None,
        azimuth_looks=None,
        sbas_deramp_mode="none",
''','''        range_looks=prepare.range_looks,
        azimuth_looks=prepare.azimuth_looks,
        sbas_deramp_mode="none",
''',path)
    src=replace_once(src,'''    print("[STAGE1] Automatic Stage-1 preparation completed.", flush=True)''','''    record_prepared(context.dataset_root, prepare)
    print("[STAGE1] Automatic Stage-1 preparation completed.", flush=True)''',path)
    return src


def patch_cli(src):
    path='pystamps/cli.py'
    src=replace_once(src,'    register_final_commands(subparsers)\n','''    register_final_commands(subparsers)
    from pystamps.workflows.application import register_application_commands
    register_application_commands(subparsers)
''',path)
    src=replace_once(src,'    if args.command in {"hybrid-fuse", "v2-acceptance"}:\n','''    if args.command == "process":
        from pystamps.workflows.application import run_application_command
        try:
            return run_application_command(args)
        except (ValueError, TypeError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Application error: {exc}") from exc

    if args.command in {"hybrid-fuse", "v2-acceptance"}:
''',path)
    src=replace_once(src,'    ensure_stage1_dataset(context)\n\n    if backend == "native":','''    from pystamps.workflow_settings import (
        apply_stamps_parameters, execution_environment, check_pending_parameters,
        pending_parameter_step, advance_pending_parameters,
    )
    requested_parameters = any(v is not None for v in run_config.stamps_parameters.values())
    if requested_parameters or pending_parameter_step(context.dataset_root) is not None:
        if backend == "native" or not run_config.runtime.validate_stage_provenance:
            raise SystemExit("Config error: managed StaMPS parameter overrides require Python orchestration and validate_stage_provenance=true")
    check_pending_parameters(context.dataset_root, args.start_step, args.end_step)
    os.environ.update(execution_environment(run_config.runtime_tuning))
    ensure_stage1_dataset(context)
    apply_stamps_parameters(context.dataset_root, run_config.stamps_parameters,
        args.start_step, dry_run=args.dry_run, gacos_enabled=run_config.gacos.enabled,
        deramp_enabled=run_config.post_unwrap_deramp.enabled)

    if backend == "native":''',path)
    # The existing report is emitted first; pending receipt advances only on a successful range.
    src=replace_once(src,'    return 1 if report.failures else 0\n','''    if not args.dry_run and not report.failures:
        advance_pending_parameters(context.dataset_root, args.start_step, args.end_step)
    return 1 if report.failures else 0
''',path)
    return src


def patch_adaptive(src):
    path='pystamps/workflows/adaptive_cli.py'
    src=replace_once(src,"    p.add_argument('--huber-delta', type=float, default=1.5, help='Used when NPZ includes parameter_scales')\n",'''    p.add_argument('--huber-delta', type=float, default=1.5, help='Used for Huber parameter adjustment')
    p.add_argument('--parameter-method', choices=('auto','ols','huber'), default='auto',
                   help='auto: use Huber when NPZ provides parameter_scales; ols: ignore scales; huber: require scales')
''',path)
    src=replace_once(src,"            result=estimate_gamma_control_parameters(project,inp['rows'],inp['cols'],inp['xy_m'],inp['quality'],\n",'''            method=getattr(args,'parameter_method','auto')
            if method=='huber' and 'parameter_scales' not in inp:
                raise ValueError('Huber parameter adjustment requires parameter_scales in the NPZ')
            scales=inp['parameter_scales'] if method!='ols' and 'parameter_scales' in inp else None
            result=estimate_gamma_control_parameters(project,inp['rows'],inp['cols'],inp['xy_m'],inp['quality'],
''',path)
    src=replace_once(src,"                parameter_scales=inp['parameter_scales'] if 'parameter_scales' in inp else None,huber_delta=args.huber_delta)","                parameter_scales=scales,huber_delta=args.huber_delta)",path)
    return src


def patch_provenance(src):
    path='pystamps/pipeline/provenance.py'
    # kriging mode changes Stage 7's input-phase selection, not only Stage 8.
    return replace_once(src,'        "sb_scla_drop_index",\n    ),','        "sb_scla_drop_index",\n        "scn_kriging_flag",\n    ),',path)


PATCHERS={
 'pystamps/config.py':patch_config,
 'pystamps/workflows/stamps.py':patch_stamps,
 'pystamps/cli.py':patch_cli,
 'pystamps/workflows/adaptive_cli.py':patch_adaptive,
 'pystamps/pipeline/provenance.py':patch_provenance,
}


def migrate(root):
    writes=dict(FILES)
    for path,fn in PATCHERS.items():
        writes[path]=fn((root/path).read_text(encoding='utf-8'))
    path='pystamps/data/production.yaml'
    writes[path]=(root/path).read_text(encoding='utf-8').rstrip()+'\n'+TEMPLATE_APPEND
    path='README.md'
    writes[path]=(root/path).read_text(encoding='utf-8').rstrip()+'''

## Configurable V2 application

Generate a documented project template with `pystamps -g pystamps.yaml`.
Use `pystamps process pystamps.yaml --plan`, `--show-config`, `--start`,
`--end`, or `--dostep` for named processing steps. The template controls
GAMMA preparation, StaMPS scientific settings, runtime resources and
experimental control/DS/hybrid paths. See [V2 application](docs/V2_APPLICATION.md).
'''
    allowed_existing=set(PATCHERS)|{'pystamps/data/production.yaml','README.md'}
    for path,src in writes.items():
        if (root/path).exists() and path not in allowed_existing:
            raise RuntimeError(f'refusing to overwrite existing file: {path}')
        if path.endswith('.py'): ast.parse(src,filename=path)
    for path,src in writes.items():
        p=root/path; p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(src.rstrip()+'\n',encoding='utf-8')
    print(f'[MIGRATED] {len(writes)} files',flush=True)
    return set(writes)


def run_logged(cmd,log,env):
    print('\n[RUN]', ' '.join(map(str,cmd)),flush=True)
    with log.open('w',encoding='utf-8') as out:
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=env,bufsize=1) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True); out.write(line)
            code=proc.wait()
    if code: raise RuntimeError(f'command failed ({code}); log: {log}')


def main():
    import tempfile
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--push',action='store_true',help='commit and push after tests pass')
    ap.add_argument('--resume',action='store_true',help='retest changes left after a failed run')
    args=ap.parse_args()
    os.environ.update(GIT_PAGER='cat',PAGER='cat')
    root=Path(git('rev-parse','--show-toplevel')).resolve(); os.chdir(root)
    if git('branch','--show-current')!=BRANCH or not git('rev-parse','HEAD').startswith(BASE):
        raise RuntimeError(f'expected {BRANCH} at {BASE}')
    allowed=set(FILES)|set(PATCHERS)|{'pystamps/data/production.yaml','README.md'}
    dirty=dirty_paths()-{VERSION}
    if args.resume:
        if not (root/MARKER).is_file() or dirty-allowed or not allowed.issubset(dirty):
            raise RuntimeError(f'cannot resume: missing migration files or unrelated changes: {sorted(dirty-allowed)}')
        changed=dirty
    else:
        if dirty or git('diff','--cached','--name-only'):
            raise RuntimeError(f'clean tree and index required (except unstaged generated version): {sorted(dirty)}')
        changed=migrate(root)
    env=os.environ.copy(); env.update(PYSTAMPS_TEST_PYTHON=sys.executable,
        PYSTAMPS_REQUIRE_NATIVE_KS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    logs=root.parent/('pystamps-v2-app-logs-'+time.strftime('%Y%m%d-%H%M%S')); logs.mkdir(exist_ok=True)
    subprocess.run(['git','add','--',*sorted(changed)],check=True)
    if VERSION in git('diff','--cached','--name-only').splitlines():
        subprocess.run(['git','restore','--staged','--',VERSION],check=True)
    run_logged(['git','diff','--cached','--check'],logs/'diff-check.log',env)
    run_logged([sys.executable,'-c','from pystamps.kernels._stage2_native import ks_distance_sorted_rows; print(ks_distance_sorted_rows)'],logs/'native-import.log',env)
    run_logged([sys.executable,'-m','pytest','tests','-q'],logs/'python.log',env)
    with tempfile.TemporaryDirectory(prefix='pystamps-app-test-') as tmp:
        config=Path(tmp)/'pystamps.yaml'
        run_logged([sys.executable,'-m','pystamps.cli','-g',str(config)],logs/'generate.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(config),'--plan'],logs/'plan.log',env)
        run_logged([sys.executable,'-m','pystamps.cli','process',str(config),'--dostep','phase.unwrap','--plan'],logs/'one-step.log',env)
        custom=Path(tmp)/'hybrid.yaml'; custom.write_text('application: {workflow: hybrid-psds}\n',encoding='utf-8')
        run_logged([sys.executable,'-m','pystamps.cli','process',str(custom),'--plan'],logs/'hybrid-plan.log',env)
    run_logged(['cargo','test','--release','--workspace','--','--test-threads=1'],logs/'rust.log',env)
    if env.get('PYSTAMPS_GOLDEN_ROOT'):
        run_logged(['cargo','test','--release','-p','pystamps-core','--lib','validation_stage1','--','--ignored','--test-threads=1'],logs/'golden.log',env)
    else:
        print('[BLOCKED] External Golden dataset not configured',flush=True)
    print('[BLOCKED] Real GAMMA production performance and independent geodetic validation not measured',flush=True)
    unexpected=dirty_paths()-changed-{VERSION}
    if unexpected: raise RuntimeError(f'unexpected changes: {sorted(unexpected)}')
    if git('diff','--name-only','--',*sorted(changed)):
        raise RuntimeError('migration files changed after staging; inspect before resume')
    run_logged(['git','diff','--cached','--check'],logs/'final-diff-check.log',env)
    print('[PASS] Available tests; logs:',logs,flush=True)
    if args.push:
        subprocess.run(['git','--no-pager','diff','--cached','--stat'],check=True)
        subprocess.run(['git','commit','-m','feat: unify project templates and configurable named workflow execution'],check=True)
        subprocess.run(['git','push','origin',BRANCH],check=True)
        print('[PUSHED]',git('rev-parse','--short','HEAD'),flush=True)
        print('[NEXT] Configure and validate a real project; no release tag or merge to main performed',flush=True)
    else: print('[READY] Tested staged changes; no commit/push requested',flush=True)

if __name__=='__main__':
    main()
