"""CLI for experimental control-network and DS research products."""
from __future__ import annotations
import os
import tempfile
from pathlib import Path
import h5py
import numpy as np
from pystamps.io.gamma import import_gamma_project
from pystamps.runtime.resources import ResourceBudget


def register_adaptive_commands(subparsers):
    from pystamps.workflows.geodetic_cli import register_geodetic_commands
    register_geodetic_commands(subparsers)
    from pystamps.workflows.geodetic_network_cli import register_network_commands
    register_network_commands(subparsers)
    from pystamps.workflows.geodetic_aps_cli import register_aps_commands
    register_aps_commands(subparsers)
    from pystamps.workflows.geodetic_densify_cli import register_densify_commands
    register_densify_commands(subparsers)
    p = subparsers.add_parser('control-estimate', help='Experimental GAMMA control-network estimation')
    p.add_argument('--gamma-root', required=True)
    p.add_argument('--input', required=True, help='NPZ: rows, cols, xy_m, quality, dates, ifg_pairs, design, candidates')
    p.add_argument('--output', required=True, help='New HDF5 output')
    p.add_argument('--cell-m', type=float, required=True)
    p.add_argument('--reference-point-id', type=int, required=True)
    p.add_argument('--reference-epoch', type=int, required=True)
    p.add_argument('--min-coherence', type=float, required=True)
    p.add_argument('--neighbors', type=int, default=6)
    p.add_argument('--per-cell', type=int, default=4)
    p.add_argument('--max-arc-m', type=float, default=np.inf)
    p.add_argument('--prior-weight', type=float, default=0.05)
    p.add_argument('--huber-delta', type=float, default=1.5, help='Used for Huber parameter adjustment')
    p.add_argument('--parameter-method', choices=('auto','ols','huber'), default='auto',
                   help='auto: use Huber when NPZ provides parameter_scales; ols: ignore scales; huber: require scales')
    p.add_argument('--scratch-dir')
    p = subparsers.add_parser('ds-link', help='Experimental GAMMA RSLC neighborhood phase linking')
    p.add_argument('--gamma-root', required=True)
    p.add_argument('--input', required=True, help='NPZ: rows, cols, dates; optional amplitude_scale')
    p.add_argument('--output', required=True, help='New HDF5 output')
    p.add_argument('--phase-aligned', action='store_true', required=True,
                   help='Confirm calibrated, coregistered and phase-aligned RSLC inputs')
    p.add_argument('--max-ks', type=float, required=True)
    p.add_argument('--radius', type=int, default=3)
    p.add_argument('--min-samples', type=int, default=8)
    p.add_argument('--reference-epoch', type=int, required=True)
    p.add_argument('--tile-size', type=int, default=128)
    p.add_argument('--backend', choices=('auto','python','native'), default='auto')
    p.add_argument('--estimator',choices=('evd','emi'),default='evd')
    p.add_argument('--emi-regularization',type=float,default=0.1)
    for key in ('control-estimate','ds-link'):
        q = subparsers.choices[key]
        q.add_argument('--cpu-threads', type=int, default=None)
        q.add_argument('--work-mib', type=int, default=256)


def _check_dates(project, values):
    dates=np.asarray(values).astype('datetime64[D]')
    if not np.array_equal(dates,project.network.acquisitions.dates):
        raise ValueError('input dates must exactly match GAMMA acquisition order (ISO YYYY-MM-DD)')


def _write_control(output, project, result, input_data):
    output=Path(output).expanduser().resolve()
    if output.exists(): raise FileExistsError(output)
    if not output.parent.is_dir(): raise FileNotFoundError(output.parent)
    fd,name=tempfile.mkstemp(prefix=output.name+'.',suffix='.tmp',dir=output.parent); os.close(fd)
    tmp=Path(name)
    try:
        with h5py.File(tmp,'w') as f:
            f.attrs.update(schema='pystamps.control_phase.v1',status='experimental',
                reference_point_id=result.reference_point_id,reference_epoch=result.reference_epoch,
                phase_units='rad',phase_orientation='source GAMMA DIFF sign; arc = node_v - node_u',
                ambiguity_method='prior-constrained local coordinate search; not global integer certification')
            arrays={'dates':project.network.acquisitions.dates.astype('S10'),'ifg_pairs':project.network.pairs,
                'point_ids':result.network.point_ids,'xy_m':result.network.xy_m,'edges':result.network.edges,
                'radar_rows':input_data['rows'][result.network.point_ids], 'radar_cols':input_data['cols'][result.network.point_ids],
                'design_rad_per_parameter':input_data['design'],'candidate_parameters':input_data['candidates'],
                'arc_parameters':result.arc_estimates.parameters,'arc_coherence':result.arc_estimates.coherence,
                'arc_offset_rad':result.arc_estimates.offset_rad,'accepted_arcs':result.accepted_arcs,
                'node_parameters':result.adjustment.nodes,'parameter_residuals':result.adjustment.residuals,
                'node_ifg_phase_rad':result.phase_adjustment.node_phase_rad,'arc_integers':result.phase_adjustment.integers,
                'arc_residual_rad':result.phase_adjustment.residual_rad,'arc_weighted_rss':result.phase_adjustment.weighted_rss,
                'arc_objective':result.phase_adjustment.objective,'arc_updates':result.phase_adjustment.updates,
                'arc_status':result.phase_adjustment.status,'acquisition_phase_rad':result.acquisition_adjustment.nodes.T,
                'temporal_ifg_residual_rad':result.acquisition_adjustment.residuals.T,
                'temporal_weighted_rss':result.acquisition_adjustment.weighted_rss}
            for k,v in arrays.items(): f.create_dataset(k,data=v)
            f.attrs['spatial_redundancy']=result.phase_adjustment.redundancy
            f.attrs['temporal_redundancy']=result.acquisition_adjustment.redundancy
            robust=result.robust_adjustment
            if robust is not None:
                f.create_dataset('parameter_arc_weights',data=robust.weights)
                f.create_dataset('parameter_scaled_residual',data=robust.scaled_residual)
                f.create_dataset('parameter_scales',data=input_data['parameter_scales'])
                f.attrs['robust_iterations']=robust.iterations
                f.attrs['robust_converged']=robust.converged
        os.link(tmp,output)
    finally: tmp.unlink(missing_ok=True)
    return output


def run_adaptive_command(args):
    if args.command in ('geodetic-support','geodetic-densify'):
        from pystamps.workflows.geodetic_densify_cli import run_densify_command
        return run_densify_command(args)
    if args.command=='geodetic-aps':
        from pystamps.workflows.geodetic_aps_cli import run_aps_command
        return run_aps_command(args)
    if args.command=='geodetic-network':
        from pystamps.workflows.geodetic_network_cli import run_network_command
        return run_network_command(args)
    if args.command=='geodetic-arcs':
        from pystamps.workflows.geodetic_cli import run_geodetic_command
        return run_geodetic_command(args)
    if args.command not in ('control-estimate','ds-link'): raise ValueError('unknown adaptive command')
    budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)
    project=import_gamma_project(args.gamma_root)
    with np.load(args.input,allow_pickle=False) as inp:
        _check_dates(project,inp['dates'])
        if args.command=='ds-link':
            from pystamps.workflows.ds_gamma import link_gamma_targets
            output=link_gamma_targets(project,inp['rows'],inp['cols'],args.output,
                phase_aligned=args.phase_aligned,max_ks=args.max_ks,radius=args.radius,
                min_samples=args.min_samples,reference=args.reference_epoch,tile_size=args.tile_size,
                backend=args.backend,budget=budget,amplitude_scale=inp['amplitude_scale'] if 'amplitude_scale' in inp else None,
                estimator=getattr(args,'estimator','evd'),emi_regularization=getattr(args,'emi_regularization',0.1))
        else:
            from pystamps.workflows.control_parameters import estimate_gamma_control_parameters
            pairs=inp['ifg_pairs']
            if pairs.dtype.kind not in 'iu' or not np.array_equal(pairs,project.network.pairs):
                raise ValueError('ifg_pairs must exactly match directed zero-based GAMMA network order')
            method=getattr(args,'parameter_method','auto')
            if method=='huber' and 'parameter_scales' not in inp:
                raise ValueError('Huber parameter adjustment requires parameter_scales in the NPZ')
            scales=inp['parameter_scales'] if method!='ols' and 'parameter_scales' in inp else None
            result=estimate_gamma_control_parameters(project,inp['rows'],inp['cols'],inp['xy_m'],inp['quality'],
                inp['design'],inp['candidates'],cell_m=args.cell_m,reference_point_id=args.reference_point_id,
                min_coherence=args.min_coherence,neighbors=args.neighbors,per_cell=args.per_cell,max_arc_m=args.max_arc_m,
                budget=budget,scratch_dir=args.scratch_dir,reference_epoch=args.reference_epoch,prior_weight=args.prior_weight,
                parameter_scales=scales,huber_delta=args.huber_delta)
            output=_write_control(args.output,project,result,inp)
    print(f'[EXPERIMENTAL] {output}')
    return 0
