"""MintPy-inspired unified project configuration and named workflow control.

The audited StaMPS path delegates to the existing runner. The three research
paths use the actual adaptive CLI commands, with explicit prerequisites and
an atomic per-task receipt. No new numerical approximation is introduced.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from importlib.resources import files
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

import yaml

APP_REVISION = 1
STAMPS = ('gamma.prepare','scatterers.coherence','scatterers.select',
          'scatterers.weed','scatterers.merge','phase.unwrap',
          'corrections.scla','corrections.scn','products.export')
CONTROL = 'control.estimate'
DS = 'ds.link'
FUSE = 'hybrid.fuse'
GEODETIC = 'arcs.estimate'
NETWORK = 'network.adjust'
APS = 'corrections.aps'
SUPPORT = 'ds.support'
DENSIFY = 'points.densify'
from pystamps.workflows.geodetic_densify_cli import SUPPORT_OPTIONS,SUPPORT_REQUIRED,DENSIFY_OPTIONS,DENSIFY_REQUIRED
from pystamps.workflows.geodetic_aps_cli import OPTIONS as APS_OPTIONS, REQUIRED as APS_REQUIRED
from pystamps.workflows.geodetic_network_cli import OPTIONS as NETWORK_OPTIONS, REQUIRED as NETWORK_REQUIRED
from pystamps.workflows.geodetic_cli import OPTIONS as GEODETIC_OPTIONS, REQUIRED as GEODETIC_REQUIRED
PROFILES = {'stamps-sbas': STAMPS, 'adaptive-psi': (CONTROL,),
            'ds-link': (DS,), 'hybrid-psds': (CONTROL, DS, FUSE), 'geodetic-psi': (GEODETIC, NETWORK, APS),
            'geodetic-psds': (GEODETIC, NETWORK, APS, SUPPORT, DENSIFY)}
DEPS = {CONTROL: (), DS: (), FUSE: (CONTROL, DS), GEODETIC: (), NETWORK: (GEODETIC,), APS: (NETWORK,), SUPPORT: (), DENSIFY: (NETWORK, APS, SUPPORT)}
SECTIONS = {CONTROL:'control', DS:'ds', FUSE:'hybrid', GEODETIC:'geodetic', NETWORK:'network_adjustment', APS:'geodetic_aps', SUPPORT:'ds_support', DENSIFY:'geodetic_densification'}
COMMANDS = {CONTROL:'control-estimate', DS:'ds-link', FUSE:'hybrid-fuse', GEODETIC:'geodetic-arcs', NETWORK:'geodetic-network', APS:'geodetic-aps', SUPPORT:'geodetic-support', DENSIFY:'geodetic-densify'}
METHODS = {CONTROL:('ols','huber'), DS:('evd_ks','emi_ks'), FUSE:('multi_anchor',), GEODETIC:('periodogram_gls',), NETWORK:('integer_consensus_gls',), APS:('local_differential_kriging',), SUPPORT:('footprint_emi_ks','footprint_evd_ks','footprint_emi_full','footprint_evd_full'), DENSIFY:('integer_consensus_gls',)}
# CLI option names map one-to-one to actual argparse options. The method is
# handled separately; there are no inert algorithm switches.
TASK_OPTIONS = {
    GEODETIC: GEODETIC_OPTIONS,
    NETWORK: NETWORK_OPTIONS,
    APS: APS_OPTIONS,
    SUPPORT: SUPPORT_OPTIONS,
    DENSIFY: DENSIFY_OPTIONS,
    CONTROL: ('cell_m','reference_point_id','reference_epoch','min_coherence',
              'neighbors','per_cell','max_arc_m','prior_weight','huber_delta','scratch_dir'),
    DS: ('phase_aligned','max_ks','radius','min_samples','reference_epoch','tile_size','backend','emi_regularization'),
    FUSE: ('same_geometry','xy_crs','phase_sign','max_anchor_distance_m','max_control_mismatch_rad',
           'max_anchor_spread_rad','min_dominant_fraction','min_model_score','min_shp','min_score_gap',
           'neighbors','min_anchors','wavelength_m','phase_to_los_sign'),
}
REQUIRED = {
    GEODETIC: GEODETIC_REQUIRED,
    NETWORK: NETWORK_REQUIRED,
    APS: APS_REQUIRED,
    SUPPORT: SUPPORT_REQUIRED,
    DENSIFY: DENSIFY_REQUIRED,
    CONTROL: ('cell_m','reference_point_id','reference_epoch','min_coherence'),
    DS: ('phase_aligned','max_ks','reference_epoch'),
    FUSE: ('same_geometry','xy_crs','phase_sign','max_anchor_distance_m','max_control_mismatch_rad',
           'max_anchor_spread_rad','min_dominant_fraction','min_model_score'),
}
BASE_SECTIONS = {'paths','runtime','ifg_selection','tolerance','tools','gacos',
                 'post_unwrap_deramp','postprocess','reference','compat',
                 'gamma_prepare','stamps_parameters','runtime_tuning','application',
                 'adaptive_resources','control','ds','hybrid','geodetic','network_adjustment','geodetic_aps','ds_support','geodetic_densification'}


class UniqueKeyLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader,node,deep=False):
    loader.flatten_mapping(node)
    result={}
    for key_node,value_node in node.value:
        key=loader.construct_object(key_node,deep=deep)
        if key in result: raise ValueError(f'duplicate YAML option: {key}')
        result[key]=loader.construct_object(value_node,deep=deep)
    return result


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,_unique_mapping)


def _mapping(x, section):
    if not isinstance(x,dict):
        raise ValueError(f'{section} must be a mapping')
    if any(not isinstance(k,str) for k in x):
        raise ValueError(f'{section} requires string keys')
    return x


def _merge(default, override):
    result=deepcopy(default)
    for key,value in override.items():
        if key in result and isinstance(result[key],dict) and isinstance(value,dict):
            result[key]=_merge(result[key],value)
        else:
            result[key]=deepcopy(value)
    return result


def load_project_config(path):
    path=Path(path).expanduser().resolve()
    defaults=yaml.safe_load(files('pystamps').joinpath('data','production.yaml').read_text(encoding='utf-8'))
    supplied=_mapping(yaml.load(path.read_text(encoding='utf-8'),Loader=UniqueKeyLoader) or {},'project config')
    unknown=set(supplied)-BASE_SECTIONS
    if unknown: raise ValueError(f'unknown configuration sections: {sorted(unknown)}')
    raw=_merge(defaults,supplied)
    for section in raw:
        _mapping(raw[section],section)
    app=raw['application']
    if set(app)-{'workflow'}: raise ValueError('unknown application option; step range is selected on the command line')
    profile=app.get('workflow','stamps-sbas')
    if profile not in PROFILES: raise ValueError(f'unknown workflow: {profile}')
    if set(raw['adaptive_resources'])-{'cpu_threads','work_mib'}:
        raise ValueError('unknown adaptive_resources option')
    for key in ('cpu_threads','work_mib'):
        value=raw['adaptive_resources'].get(key)
        if value is not None and (type(value) is not int or value<1):
            raise ValueError(f'adaptive_resources.{key} must be a positive integer or null')
    for task,section in SECTIONS.items():
        opts=raw[section]
        if task in (NETWORK,APS,DENSIFY) and opts.get('input') is not None:
            raise ValueError(f'{section} uses its upstream output; do not specify input')
        if set(opts)-set(TASK_OPTIONS[task])-{'method','input','output'}:
            raise ValueError(f'unknown {section} options: {sorted(set(opts)-set(TASK_OPTIONS[task])-{"method","input","output"})}')
        if opts.get('method') not in METHODS[task]:
            raise ValueError(f'{section}.method must be one of {METHODS[task]}')
    from pystamps.config import parse_run_config
    parse_run_config(raw)
    if set(raw['paths'])-{'work_dir','data_dir','rslc_dir','diff_dir','mli_dir','dem_dir','rslc_tab','itab'}:
        raise ValueError('unknown paths option')
    return raw


def select_steps(profile, start=None, end=None, dostep=None, *, export=True):
    tasks=PROFILES[profile]
    if profile=='stamps-sbas' and not export:
        tasks=tasks[:-1]
    if dostep is not None:
        if start is not None or end is not None:
            raise ValueError('--dostep cannot be combined with --start/--end')
        start=end=dostep
    try:
        a=tasks.index(start) if start is not None else 0
        b=tasks.index(end) if end is not None else len(tasks)-1
    except ValueError as exc:
        raise ValueError(f'unknown or disabled step; choose from {tasks}') from exc
    if a>b: raise ValueError('--start is after --end')
    return tasks[a:b+1]


def _absolute(value, base):
    if not isinstance(value,str) or not value.strip():
        raise ValueError('nonempty path string required')
    p=Path(os.path.expandvars(value)).expanduser()
    return (base/p).resolve() if not p.is_absolute() else p.resolve()


def project_locations(raw, config_path):
    base=Path(config_path).resolve().parent
    paths=raw['paths']
    work=_absolute(paths['work_dir'],base) if paths.get('work_dir') else base
    # Keep legacy GAMMA path conventions: data_dir is relative to work_dir.
    data=_absolute(paths['data_dir'],work) if paths.get('data_dir') else work.parent
    return base,work,data


def task_output(raw, task, work):
    path=_absolute(raw[SECTIONS[task]]['output'],work)
    if path.suffix.lower() not in {'.h5','.hdf5'}:
        raise ValueError('research output must have .h5 or .hdf5 suffix')
    return path


def _required_options(task,opts):
    extra=('linked_epoch_sigma_rad',) if task==DENSIFY and opts.get('ds_observation')=='linked' else ()
    if task==SUPPORT and opts.get('method','').endswith('_ks'): extra=('max_ks',)
    return (*REQUIRED[task],*extra)


def task_args(raw,task,base,work,data):
    section=SECTIONS[task]; opts=raw[section]
    mandatory=('output',*_required_options(task,opts)) if task in (NETWORK,APS,DENSIFY) else ('input','output',*_required_options(task,opts))
    missing=[k for k in mandatory if opts.get(k) is None]
    if missing: raise ValueError(f'{section}: configure {missing} before running')
    input_path=task_output(raw,DEPS[task][0],work) if task in (NETWORK,APS,DENSIFY) else _absolute(opts['input'],base)
    output=task_output(raw,task,work)
    if output==input_path: raise ValueError('task input and output must be distinct')
    if task==DENSIFY:
        args=[COMMANDS[task],'--gamma-root',str(data),'--network',str(input_path),'--output',str(output)]
    elif task in (NETWORK,APS):
        args=[COMMANDS[task],'--arcs' if task==NETWORK else '--network',str(input_path),'--output',str(output)]
    else:
        args=[COMMANDS[task],'--gamma-root',str(data),'--input',str(input_path),'--output',str(output)]
    inputs=[input_path]
    if task==CONTROL:
        args.extend(('--parameter-method',opts['method']))
    if task==DS:
        args.extend(('--estimator', 'emi' if opts['method']=='emi_ks' else 'evd'))
    if task==SUPPORT:
        _,estimator,selection=opts['method'].split('_')
        if selection=='full' and opts.get('max_ks') is not None:
            raise ValueError('full footprint method requires ds_support.max_ks: null')
        args.extend(('--estimator',estimator,'--support-selection',selection))
        if opts.get('phase_manifest') is not None:
            if opts.get('phase_aligned') is not False: raise ValueError('phase_manifest requires phase_aligned: false to prevent double correction')
            from pystamps.io.gamma.star_phase import manifest_inputs
            inputs.extend(manifest_inputs(_absolute(opts['phase_manifest'],base)))
    if task==DENSIFY:
        for dep,flag in ((APS,'--aps'),(SUPPORT,'--support')):
            p=task_output(raw,dep,work)
            if p==output: raise ValueError('densification output must differ from dependency products')
            args.extend((flag,str(p))); inputs.append(p)
    if task==FUSE:
        for dep,flag in ((CONTROL,'--control'),(DS,'--linked')):
            p=task_output(raw,dep,work)
            if p==output: raise ValueError('hybrid output must differ from dependency products')
            args.extend((flag,str(p))); inputs.append(p)
    for k in TASK_OPTIONS[task]:
        v=opts.get(k)
        if v is None: continue
        flag='--'+k.replace('_','-')
        if task==SUPPORT and k=='phase_aligned' and opts.get('phase_manifest') is not None: continue
        if k in ('phase_aligned','same_geometry','phase_geometry_confirmed'):
            if v is not True: raise ValueError(f'{section}.{k} must explicitly be true before running')
            args.append(flag)
        else:
            if type(v) not in {str,int,float}: raise ValueError(f'invalid {section}.{k}')
            if k in ('scratch_dir','phase_manifest'): v=_absolute(v,base)
            if isinstance(v,float) and not math.isfinite(v): raise ValueError(f'{section}.{k} must be finite or null')
            args.extend((flag,str(v)))
    res=raw['adaptive_resources']
    for k in ('cpu_threads','work_mib'):
        if res.get(k) is not None:
            args.extend(('--'+k.replace('_','-'),str(res[k])))
    return args,inputs,output


def _stat(path):
    p=Path(path).resolve(); s=p.stat()
    if not p.is_file(): raise ValueError(f'expected input file: {p}')
    return {'path':str(p),'size':s.st_size,'mtime_ns':s.st_mtime_ns,'inode':s.st_ino}


def _sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _software_signature():
    root=Path(__file__).resolve().parents[1]
    h=hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        if '__pycache__' in path.parts: continue
        h.update(str(path.relative_to(root)).encode()); h.update(path.read_bytes())
    for path in sorted((root/'kernels').glob('*.so')):
        h.update(json.dumps(_stat(path),sort_keys=True).encode())
    return h.hexdigest()


def _project_signature(project):
    # Metadata fingerprint, not a byte-for-byte hash of multi-TB SAR files.
    src=project.source
    p=[src.rslc_tab,src.itab]
    for a in src.acquisitions:
        p.extend((a.rslc,a.par,a.mli,a.mli_par))
    for i in src.interferograms:
        p.extend((i.diff,i.base,i.diff_par,i.off,i.coherence))
    paths=sorted({str(Path(x).resolve()) for x in p if x is not None})
    return _sha([_stat(x) for x in paths])


def receipt_matches(record,signature,output):
    if not record or record.get('status')!='completed' or record.get('signature')!=signature:
        return False
    try: return record.get('output')==_stat(output)
    except (OSError,ValueError): return False


def _write_json(path,payload):
    path=Path(path)
    fd,name=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(payload,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
            f.flush(); os.fsync(f.fileno())
        os.replace(name,path)
    finally: Path(name).unlink(missing_ok=True)


@contextmanager
def _lock(state_dir):
    state_dir.mkdir(parents=True,exist_ok=True)
    path=state_dir/'lock'
    try: fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    except FileExistsError as exc:
        raise RuntimeError(f'project application locked: {path}; inspect running process before removing stale lock') from exc
    try:
        with os.fdopen(fd,'w') as f: f.write(str(os.getpid())+'\n')
        yield
    finally: path.unlink(missing_ok=True)


def _read_state(state_dir):
    p=state_dir/'state.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {}


def _run(command,cwd,env=None):
    print('[RUN]', ' '.join(map(str,command)),flush=True)
    subprocess.run(command,cwd=cwd,env=env,check=True)


def _validate_research_argv(argv):
    # Use the same CLI schema as the actual commands, including required flags.
    from pystamps.workflows.adaptive_cli import register_adaptive_commands
    from pystamps.workflows.final_cli import register_final_commands
    p=argparse.ArgumentParser(prog='pystamps process')
    sub=p.add_subparsers(dest='command',required=True)
    register_adaptive_commands(sub); register_final_commands(sub)
    p.parse_args(argv)


def _research(raw, tasks, base, work, data, config_path, *, rerun):
    from pystamps.io.gamma import import_gamma_project
    from pystamps.project_paths import resolve_project_paths, export_project_paths
    work.mkdir(parents=True,exist_ok=True)
    state_dir=work/'.pystamps-app'
    with _lock(state_dir):
        state=_read_state(state_dir)
        # Resolve component overrides using the same project discovery as production.
        paths=resolve_project_paths(config_path=config_path,cli_work_dir=work,cli_data_dir=data,cwd=base,strict_gamma=True)
        export_project_paths(paths)
        source_sig=_project_signature(import_gamma_project(data))
        software_sig=_software_signature()
        env=os.environ.copy()
        selected=set(tasks)
        required=set(tasks)
        pending=list(required)
        while pending:
            for dep in DEPS[pending.pop()]:
                if dep not in required: required.add(dep); pending.append(dep)
        specs={t:task_args(raw,t,base,work,data) for t in (CONTROL,DS,FUSE,GEODETIC,NETWORK,APS,SUPPORT,DENSIFY) if t in required}
        outputs=[s[2] for s in specs.values()]
        if len(set(outputs))!=len(outputs): raise ValueError('research output paths must be unique')
        primary_inputs={s[1][0] for t,s in specs.items() if t not in (NETWORK,APS,DENSIFY)}
        if set(outputs)&primary_inputs: raise ValueError('research outputs must not overwrite NPZ inputs')
        for t,(argv,inputs,output) in specs.items():
            _validate_research_argv(argv)
            if t not in (NETWORK,APS,DENSIFY) and not inputs[0].is_file(): raise FileNotFoundError(inputs[0])
        def signature(task):
            argv,inputs,_=specs[task]
            return _sha({'revision':APP_REVISION,'argv':argv,'source':source_sig,'software':software_sig,'inputs':[_stat(p) for p in inputs]})
        def require_current(dep):
            for ancestor in DEPS[dep]: require_current(ancestor)
            if not receipt_matches(state.get(dep),signature(dep),specs[dep][2]):
                raise RuntimeError(f'workflow requires current {dep}; run that step first (or rerun the range)')
        for task in tasks:
            for dep in DEPS[task]: require_current(dep)
            argv,inputs,output=specs[task]
            sig=signature(task)
            if not rerun and receipt_matches(state.get(task),sig,output):
                print(f'[SKIP_CURRENT] {task}',flush=True); continue
            if output.exists():
                if not rerun:
                    raise RuntimeError(f'stale or unmanaged {output}; use --rerun to archive and regenerate, or a new output path')
                archive=output.with_name(output.name+'.bak.'+uuid.uuid4().hex[:12])
                output.rename(archive); print(f'[ARCHIVE] {archive}',flush=True)
            output.parent.mkdir(parents=True,exist_ok=True)
            started=time.monotonic()
            state[task]={'status':'running','signature':sig,'output_path':str(output)}
            _write_json(state_dir/'state.json',state)
            try:
                _run([sys.executable,'-m','pystamps.cli',*argv],base,env)
                state[task]={'status':'completed','signature':sig,'output':_stat(output),'seconds':time.monotonic()-started}
            except BaseException:
                state[task]['status']='failed'; raise
            finally:
                _write_json(state_dir/'state.json',state)
    return 0


def _stamps(raw,tasks,base,work,data):
    # One contiguous legacy run retains its native dispatch and provenance.
    from pystamps.config import load_config
    if raw['runtime'].get('backend')=='native':
        raise ValueError('managed stamps-sbas requires Python orchestration (runtime.backend=auto/threads/processes/gpu); native kernels remain selectable')
    legacy=[STAMPS.index(t)+1 for t in tasks if t!='products.export']
    run_raw=deepcopy(raw)
    export='products.export' in tasks
    run_raw['postprocess']['enabled']=False  # independent named export below
    with tempfile.TemporaryDirectory(prefix='pystamps-config-') as tmp:
        effective=Path(tmp)/'effective.yaml'
        effective.write_text(yaml.safe_dump(run_raw,sort_keys=False),encoding='utf-8')
        run_config=load_config(effective)  # validate all native production settings before run
        if legacy:
            _run([sys.executable,'-m','pystamps.cli','--config',str(effective),'run',
                  '--dataset',str(work),'--data-dir',str(data),'--start-step',str(legacy[0]),'--end-step',str(legacy[-1])],base)
        if export:
            from pystamps.pipeline.postprocess_runner import run_engineering_postprocess
            for name in ('ps2.mat','phuw2.mat','scla2.mat','scn2.mat'):
                if not (work/name).is_file(): raise FileNotFoundError(work/name)
            from pystamps.workflow_settings import check_pending_parameters,apply_stamps_parameters,check_prepared
            check_pending_parameters(work,9,9)
            check_prepared(work,run_config.gamma_prepare)
            apply_stamps_parameters(work,run_config.stamps_parameters,9,dry_run=True,
                gacos_enabled=run_config.gacos.enabled,deramp_enabled=run_config.post_unwrap_deramp.enabled)
            run_engineering_postprocess(work,run_config.postprocess)
    return 0


def register_application_commands(subparsers):
    p=subparsers.add_parser('process',help='Run a configured named workflow (MintPy-style step selection)')
    p.add_argument('template',nargs='?',default='pystamps.yaml')
    p.add_argument('--start'); p.add_argument('--end'); p.add_argument('--dostep')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--plan',action='store_true',help='Print resolved task plan; do not touch project data')
    mode.add_argument('--status',action='store_true',help='Print last research receipts or legacy production status')
    mode.add_argument('--show-config',action='store_true',help='Print merged effective YAML configuration')
    p.add_argument('--rerun',action='store_true',help='Research only: archive selected existing products, then recompute')


def run_application_command(args):
    config_path=Path(args.template).expanduser().resolve()
    raw=load_project_config(config_path)
    profile=raw['application']['workflow']
    tasks=select_steps(profile,args.start,args.end,args.dostep,export=raw['postprocess']['enabled'])
    base,work,data=project_locations(raw,config_path)
    if args.show_config:
        print(yaml.safe_dump(raw,sort_keys=False),end=''); return 0
    if args.plan:
        # Plan remains useful even before users supply experimental input NPZs.
        out={'workflow':profile,'work_dir':str(work),'data_dir':str(data),'tasks':[]}
        for task in tasks:
            if profile=='stamps-sbas':
                methods={'gamma.prepare':raw['gamma_prepare']['candidate_source'], 'scatterers.coherence':raw['runtime']['stage2_kernel_backend'], 'scatterers.select':raw['stamps_parameters'].get('select_method') or 'existing/default', 'phase.unwrap':raw['stamps_parameters'].get('unwrap_method') or 'existing/default', 'corrections.scla':'StaMPS L2', 'corrections.scn':{'y':'kriging','n':'stamps_filter'}.get(raw['stamps_parameters'].get('scn_kriging_flag'),'existing/default')}
                out['tasks'].append({'task':task,'legacy_step':None if task=='products.export' else STAMPS.index(task)+1,'method':methods.get(task,'existing production algorithm')})
            else:
                opts=raw[SECTIONS[task]]
                out['tasks'].append({'task':task,'method':opts['method'],'depends_on':DEPS[task],
                  'output':str(task_output(raw,task,work)),'missing':[k for k in (_required_options(task,opts) if task in (NETWORK,APS,DENSIFY) else ('input',*_required_options(task,opts))) if opts.get(k) is None or (k in ('phase_aligned','same_geometry','phase_geometry_confirmed') and opts.get(k) is not True)]})
        print(json.dumps(out,indent=2)); return 0
    if args.status:
        if profile=='stamps-sbas':
            _run([sys.executable,'-m','pystamps.cli','--config',str(config_path),'status','--dataset',str(work)],base)
        else:
            print(json.dumps({'workflow':profile,'last_receipts':_read_state(work/'.pystamps-app')},indent=2))
        return 0
    if profile=='stamps-sbas':
        if args.rerun: raise ValueError('legacy production reuses provenance; select affected start step or use a new work_dir')
        return _stamps(raw,tasks,base,work,data)
    return _research(raw,tasks,base,work,data,config_path,rerun=args.rerun)
