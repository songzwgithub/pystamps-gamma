"""CLI options for the S01 physical arc estimator."""
from __future__ import annotations
from dataclasses import fields
import numpy as np
from pystamps.phase.geodetic_arc import ArcFitConfig
from pystamps.runtime.resources import ResourceBudget

FIT_OPTIONS=tuple(f.name for f in fields(ArcFitConfig))
OPTIONS=('phase_geometry_confirmed','xy_crs','topo_sign','los_sign','geometry_epoch','range_looks','azimuth_looks',
         'cell_m','reference_point_id','max_arc_m','neighbors','per_cell','min_quality','epoch_sigma_rad','ifg_sigma_rad','scratch_dir',
         'quality_method','amplitude_window_epochs','amplitude_log_shift','amplitude_outlier_sigma','amplitude_min_segment','parallel_backend','augmentation_method','augmentation_max_points','augmentation_max_attempts',*FIT_OPTIONS)
REQUIRED=('phase_geometry_confirmed','xy_crs','topo_sign','los_sign','cell_m','reference_point_id','max_arc_m',
          'epoch_sigma_rad','ifg_sigma_rad','height_bound_m','height_step_m','velocity_bound_mm_yr','velocity_step_mm_yr','max_abs_node_height_m')


def register_geodetic_commands(subparsers):
    p=subparsers.add_parser('geodetic-arcs',help='GAMMA physical arc estimation (S01, no displacement output)')
    for key in ('gamma-root','input','output'): p.add_argument('--'+key,required=True)
    p.add_argument('--phase-geometry-confirmed',action='store_true',required=True)
    p.add_argument('--xy-crs',required=True)
    for key in ('topo-sign','los-sign'): p.add_argument('--'+key,type=int,choices=(-1,1),required=True)
    p.add_argument('--geometry-epoch',type=int,default=0)
    p.add_argument('--range-looks',type=int); p.add_argument('--azimuth-looks',type=int)
    p.add_argument('--reference-point-id',type=int,required=True)
    for key in ('cell-m','max-arc-m','epoch-sigma-rad','ifg-sigma-rad'): p.add_argument('--'+key,type=float,required=True)
    p.add_argument('--neighbors',type=int,default=6); p.add_argument('--per-cell',type=int,default=4)
    p.add_argument('--min-quality',type=float,default=0.)
    p.add_argument('--quality-method',choices=('external','segmented_amplitude'),default='external')
    p.add_argument('--amplitude-window-epochs',type=int,default=8)
    p.add_argument('--amplitude-log-shift',type=float,default=0.5)
    p.add_argument('--amplitude-outlier-sigma',type=float,default=6.)
    p.add_argument('--amplitude-min-segment',type=int,default=8)
    p.add_argument('--parallel-backend',choices=('auto','serial','threads'),default='serial')
    p.add_argument('--augmentation-method',choices=('off','bridge_repair'),default='off')
    p.add_argument('--augmentation-max-points',type=int,default=500)
    p.add_argument('--augmentation-max-attempts',type=int,default=1500)
    p.add_argument('--scratch-dir'); p.add_argument('--cpu-threads',type=int); p.add_argument('--work-mib',type=int,default=1024)
    from dataclasses import MISSING
    for f in fields(ArcFitConfig):
        kw={'choices':('local','strict')} if f.name=='search_policy' else {'type':int if f.name in ('min_observations','max_seeds','max_iterations','max_grid_candidates') else float}
        if f.default is MISSING: kw['required']=True
        else: kw['default']=f.default
        p.add_argument('--'+f.name.replace('_','-'),**kw)


def run_geodetic_command(args):
    from pystamps.io.gamma import import_gamma_project
    from pystamps.workflows.geodetic_arcs import estimate_gamma_geodetic_arcs
    cfg=ArcFitConfig(**{k:getattr(args,k) for k in FIT_OPTIONS})
    budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)
    project=import_gamma_project(args.gamma_root)
    with np.load(args.input,allow_pickle=False) as inp:
        if not np.array_equal(inp['dates'].astype('datetime64[D]'),project.network.acquisitions.dates): raise ValueError('input dates must match original GAMMA order')
        if inp['ifg_pairs'].dtype.kind not in 'iu' or not np.array_equal(inp['ifg_pairs'],project.network.pairs): raise ValueError('input IFG pairs must match directed GAMMA network')
        quality_keys=('quality_method','amplitude_window_epochs','amplitude_log_shift','amplitude_outlier_sigma','amplitude_min_segment')
        options={k:getattr(args,k) for k in OPTIONS if k not in FIT_OPTIONS and k not in quality_keys}
        method=getattr(args,'quality_method','external'); quality=inp['quality'] if method=='external' else None
        if method=='segmented_amplitude':
            from pystamps.quality.segmented import segmented_amplitude_quality
            q=segmented_amplitude_quality(inp['amplitude'],project.network.acquisitions.dates,window_epochs=args.amplitude_window_epochs,
                log_shift=args.amplitude_log_shift,outlier_sigma=args.amplitude_outlier_sigma,min_segment=args.amplitude_min_segment,work_bytes=budget.work_bytes)
            quality=q.quality; options.update(epoch_valid=q.valid,amplitude_break_count=q.break_count,quality_source=method)
        # Optional calibrated vectors override the scalar settings; exact axes validated.
        for k in ('epoch_sigma_rad','ifg_sigma_rad'):
            if k in inp: options[k]=inp[k]
        if "point_variance_scale" in inp: options["point_variance_scale"]=inp["point_variance_scale"]
        output=estimate_gamma_geodetic_arcs(project,inp['rows'],inp['cols'],inp['xy_m'],quality,args.output,
                 config=cfg,budget=budget,**options)
    print(f'[ARC_ESTIMATION_ONLY] {output}')
    return 0
