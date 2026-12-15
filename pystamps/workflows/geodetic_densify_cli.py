"""S04 support-aligned DS and conditional geodetic densification commands."""
from dataclasses import fields,MISSING
import numpy as np
from pystamps.phase.geodetic_arc import ArcFitConfig
from pystamps.runtime.resources import ResourceBudget

SUPPORT_OPTIONS=('xy_crs','range_looks','azimuth_looks','reference_epoch','phase_aligned','phase_sign','max_ks','max_mismatch_rad','min_match_fraction','min_samples','min_support_fraction','min_model_score','emi_regularization','backend','tile_size','parallel_backend','phase_manifest','max_star_closure_rad')
SUPPORT_REQUIRED=('xy_crs','range_looks','azimuth_looks','reference_epoch','phase_aligned','phase_sign','max_mismatch_rad')
FIT_OPTIONS=tuple(f.name for f in fields(ArcFitConfig) if f.name!='max_geometry_error_rad')
DENSIFY_OPTIONS=('max_anchor_distance_m','neighbors','min_anchors','min_consensus_fraction','min_temporal_redundancy','max_temporal_rms_rad','max_fit_rms_rad','anchor_policy','scratch_dir','temporal_qc','temporal_alpha','temporal_max_cycles','temporal_min_gap','temporal_max_errors','temporal_max_hypotheses','temporal_integer_kernel','ds_observation','linked_epoch_sigma_rad','max_linked_geometry_error_rad','parallel_backend',*FIT_OPTIONS)
DENSIFY_REQUIRED=('max_anchor_distance_m',*(f.name for f in fields(ArcFitConfig) if f.default is MISSING))


def register_densify_commands(subparsers):
    p=subparsers.add_parser('geodetic-support',help='S04 DS linking on complete GAMMA multilook support')
    for key in ('gamma-root','input','output','xy-crs'): p.add_argument('--'+key,required=True)
    for key in ('range-looks','azimuth-looks','reference-epoch'): p.add_argument('--'+key,type=int,required=True)
    p.add_argument('--phase-aligned',action='store_true')
    p.add_argument('--phase-manifest')
    p.add_argument('--max-star-closure-rad',type=float,default=.3)
    p.add_argument('--phase-sign',type=int,choices=(-1,1),required=True)
    p.add_argument('--max-ks',type=float)
    p.add_argument('--max-mismatch-rad',type=float,required=True)
    p.add_argument('--support-selection',choices=('ks','full'),default='ks')
    p.add_argument('--min-match-fraction',type=float,default=.75); p.add_argument('--min-samples',type=int,default=8)
    p.add_argument('--min-support-fraction',type=float,default=.5); p.add_argument('--min-model-score',type=float,default=.7)
    p.add_argument('--estimator',choices=('emi','evd'),default='emi'); p.add_argument('--emi-regularization',type=float,default=.1)
    p.add_argument('--backend',choices=('auto','python','native'),default='auto'); p.add_argument('--tile-size',type=int,default=32)
    p=subparsers.add_parser('geodetic-densify',help='S04 DS-assisted physical densification and APS correction')
    for key in ('gamma-root','network','aps','support','output'): p.add_argument('--'+key,required=True)
    p.add_argument('--max-anchor-distance-m',type=float,required=True); p.add_argument('--neighbors',type=int,default=6); p.add_argument('--min-anchors',type=int,default=2)
    p.add_argument('--min-consensus-fraction',type=float,default=.75); p.add_argument('--min-temporal-redundancy',type=int,default=1); p.add_argument('--max-temporal-rms-rad',type=float,default=.6); p.add_argument('--max-fit-rms-rad',type=float,default=2.)
    p.add_argument('--anchor-policy',choices=('unflagged','all_estimable'),default='unflagged'); p.add_argument('--scratch-dir')
    p.add_argument('--temporal-qc',choices=('off','diagnose','reject'),default='diagnose')
    p.add_argument('--temporal-alpha',type=float,default=.01); p.add_argument('--temporal-max-cycles',type=int,default=2); p.add_argument('--temporal-min-gap',type=float,default=9.)
    p.add_argument('--temporal-max-errors',type=int,choices=(1,2),default=1); p.add_argument('--temporal-max-hypotheses',type=int,default=1000000)
    p.add_argument('--temporal-integer-kernel',choices=('auto','python','native'),default='auto')
    p.add_argument('--ds-observation',choices=('raw_diff','linked'),default='raw_diff')
    p.add_argument('--linked-epoch-sigma-rad',type=float)
    p.add_argument('--max-linked-geometry-error-rad',type=float,default=.3)
    for f in fields(ArcFitConfig):
        if f.name not in FIT_OPTIONS: continue
        kw={'choices':('local','strict')} if f.name=='search_policy' else {'type':int if f.name in ('min_observations','max_seeds','max_iterations','max_grid_candidates') else float}
        if f.default is MISSING: kw['required']=True
        else: kw['default']=f.default
        p.add_argument('--'+f.name.replace('_','-'),**kw)
    for key in ('geodetic-support','geodetic-densify'):
        q=subparsers.choices[key]; q.add_argument('--parallel-backend',choices=('auto','serial','threads'),default='auto' if key=='geodetic-support' else 'serial'); q.add_argument('--cpu-threads',type=int); q.add_argument('--work-mib',type=int,default=1024)


def run_densify_command(args):
    from pystamps.io.gamma import import_gamma_project
    project=import_gamma_project(args.gamma_root)
    budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)
    if args.command=='geodetic-support':
        from pystamps.workflows.geodetic_support import prepare_ds_support
        with np.load(args.input,allow_pickle=False) as inp:
            if not np.array_equal(inp['dates'].astype('datetime64[D]'),project.network.acquisitions.dates) or inp['ifg_pairs'].dtype.kind not in 'iu' or not np.array_equal(inp['ifg_pairs'],project.network.pairs): raise ValueError('input acquisition and directed IFG order must match GAMMA')
            out=prepare_ds_support(project,inp['rows'],inp['cols'],inp['xy_m'],args.output,
                budget=budget,estimator=args.estimator,support_selection=args.support_selection,amplitude_scale=inp['amplitude_scale'] if 'amplitude_scale' in inp else None,
                point_variance_scale=inp['point_variance_scale'] if 'point_variance_scale' in inp else None,
                **{k:getattr(args,k) for k in SUPPORT_OPTIONS})
    elif args.command=='geodetic-densify':
        from pystamps.workflows.geodetic_densify import densify_geodetic
        cfg=ArcFitConfig(**{k:getattr(args,k) for k in FIT_OPTIONS})
        out=densify_geodetic(project,args.network,args.aps,args.support,args.output,config=cfg,budget=budget,
                **{k:getattr(args,k) for k in DENSIFY_OPTIONS if k not in FIT_OPTIONS})
    else: raise ValueError('unknown S04 command')
    print(f'[S04_RESEARCH] {out}',flush=True)
    return 0
