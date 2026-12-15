"""R10 hybrid workflow and read-only production acceptance commands."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from pystamps.runtime.resources import ResourceBudget


def register_final_commands(subparsers):
    p=subparsers.add_parser('hybrid-fuse',help='Experimental PS-control constrained DS phase densification')
    p.add_argument('--gamma-root',required=True)
    p.add_argument('--control',required=True,help='control-estimate HDF5 output')
    p.add_argument('--linked',required=True,help='ds-link HDF5 output')
    p.add_argument('--input',required=True,help='NPZ: rows, cols, xy_m, dates, acquisition_design, candidates')
    p.add_argument('--output',required=True,help='New hybrid HDF5 product')
    p.add_argument('--same-geometry',action='store_true',required=True,
                   help='Confirm the same radar grid, metric CRS and phase preprocessing for DIFF and aligned RSLC')
    p.add_argument('--xy-crs',required=True,help='Projected metric CRS shared by control and target coordinates')
    p.add_argument('--phase-sign',type=int,choices=(-1,1),required=True,help='Map SLC linked phase to directed GAMMA DIFF sign')
    p.add_argument('--max-anchor-distance-m',type=float,required=True)
    p.add_argument('--max-control-mismatch-rad',type=float,required=True)
    p.add_argument('--max-anchor-spread-rad',type=float,required=True)
    p.add_argument('--min-dominant-fraction',type=float,required=True)
    p.add_argument('--min-model-score',type=float,required=True)
    p.add_argument('--min-shp',type=int,default=8)
    p.add_argument('--min-score-gap',type=float,default=0)
    p.add_argument('--neighbors',type=int,default=4)
    p.add_argument('--min-anchors',type=int,default=2)
    p.add_argument('--wavelength-m',type=float)
    p.add_argument('--phase-to-los-sign',type=int,choices=(-1,1),help='Map source phase to positive-toward-radar LOS equivalent')
    p.add_argument('--cpu-threads',type=int,default=None)
    p.add_argument('--work-mib',type=int,default=1024)
    p=subparsers.add_parser('v2-acceptance',help='Read-only regression comparison of production engineering products')
    p.add_argument('--baseline',required=True,help='Directory containing baseline corrected_timeseries.h5 and velocity NPZ files')
    p.add_argument('--candidate',required=True,help='Separate V2 engineering-product directory')
    p.add_argument('--output',required=True,help='New JSON acceptance report')
    p.add_argument('--timeseries-tolerance-mm',type=float,default=0.1)
    p.add_argument('--velocity-tolerance-mm-yr',type=float,default=0.1)
    p.add_argument('--baseline-time-log',help='Successful GNU /usr/bin/time -v baseline record')
    p.add_argument('--candidate-time-log',help='Successful GNU /usr/bin/time -v candidate record')
    p.add_argument('--max-runtime-ratio',type=float,default=1.10)
    p.add_argument('--max-rss-ratio',type=float,default=1.10)
    p.add_argument('--work-mib',type=int,default=1024)


def run_final_command(args):
    budget=ResourceBudget.detect(cpu_threads=getattr(args,'cpu_threads',None),work_bytes=args.work_mib*1024**2)
    if args.command=='hybrid-fuse':
        from pystamps.io.gamma import import_gamma_project
        from pystamps.workflows.hybrid import fuse_gamma_ps_ds
        project=import_gamma_project(args.gamma_root)
        with np.load(args.input,allow_pickle=False) as inp:
            path=fuse_gamma_ps_ds(project,args.control,args.linked,inp,args.output,
                same_geometry=args.same_geometry,phase_sign=args.phase_sign,xy_crs=args.xy_crs,
                max_anchor_distance_m=args.max_anchor_distance_m,max_control_mismatch_rad=args.max_control_mismatch_rad,
                max_anchor_spread_rad=args.max_anchor_spread_rad,min_dominant_fraction=args.min_dominant_fraction,
                min_model_score=args.min_model_score,min_shp=args.min_shp,min_score_gap=args.min_score_gap,
                neighbors=args.neighbors,min_anchors=args.min_anchors,budget=budget,wavelength_m=args.wavelength_m,
                phase_to_los_sign=args.phase_to_los_sign)
        print(f'[EXPERIMENTAL] {path}')
        return 0
    if args.command=='v2-acceptance':
        from pystamps.workflows.acceptance import compare_production_products,write_report
        if Path(args.output).exists(): raise FileExistsError(args.output)
        report=compare_production_products(args.baseline,args.candidate,budget=budget,
                timeseries_tolerance_mm=args.timeseries_tolerance_mm,velocity_tolerance_mm_yr=args.velocity_tolerance_mm_yr,
                baseline_time_log=args.baseline_time_log,candidate_time_log=args.candidate_time_log,
                max_runtime_ratio=args.max_runtime_ratio,max_rss_ratio=args.max_rss_ratio)
        write_report(args.output,report)
        print(json.dumps(report,indent=2,allow_nan=False))
        return {'PASS_REGRESSION':0,'BLOCKED_PERFORMANCE_NOT_MEASURED':2,'FAIL':1}[report['status']]
    raise ValueError('unknown final workflow command')
