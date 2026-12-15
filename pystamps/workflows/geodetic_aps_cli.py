"""S03 APS correction command."""
from dataclasses import fields,MISSING
from pystamps.corrections.atmosphere.geodetic_aps import APSConfig
from pystamps.runtime.resources import ResourceBudget

OPTIONS=tuple(f.name for f in fields(APSConfig))+('scratch_dir',)
REQUIRED=tuple(f.name for f in fields(APSConfig) if f.default is MISSING)

def register_aps_commands(subparsers):
    p=subparsers.add_parser('geodetic-aps',help='S03 local differential kriging and model refit')
    p.add_argument('--network',required=True); p.add_argument('--output',required=True)
    for f in fields(APSConfig):
        kw={}
        if f.name=='deformation_model': kw['choices']=('linear','linear_annual','quadratic_annual')
        elif f.name=='anchor_policy': kw['choices']=('all_estimable','unflagged')
        elif f.name=='kriging_solver': kw['choices']=('joint','separate')
        elif f.name=='covariance_method': kw['choices']=('fixed','pooled_robust')
        else: kw['type']=int if f.name in ('neighbors','min_neighbors','temporal_min_samples','min_observations','variogram_max_points','variogram_max_epochs','variogram_bins') else float
        if f.default is MISSING: kw['required']=True
        else: kw['default']=f.default
        p.add_argument('--'+f.name.replace('_','-'),**kw)
    p.add_argument('--scratch-dir'); p.add_argument('--cpu-threads',type=int); p.add_argument('--work-mib',type=int,default=1024)

def run_aps_command(args):
    from pystamps.workflows.geodetic_aps import correct_geodetic_aps
    cfg=APSConfig(**{f.name:getattr(args,f.name) for f in fields(APSConfig)})
    budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)
    out=correct_geodetic_aps(args.network,args.output,config=cfg,budget=budget,scratch_dir=args.scratch_dir)
    print(f'[APS_CORRECTED_SOURCE_PHASE] {out}',flush=True)
    return 0
