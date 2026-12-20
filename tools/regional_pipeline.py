#!/usr/bin/env python3
"""Orchestrate the validated component-relative regional chain; never claim an absolute datum."""
import argparse, hashlib, json, os, subprocess, sys, time, fcntl
from pathlib import Path
TOOLS=Path(__file__).resolve().parent
REPO=TOOLS.parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',required=True,type=Path);p.add_argument('--config',type=Path);p.add_argument('--workers',type=int,default=8);p.add_argument('--reuse',type=Path,help='Explicit JSON mapping stage names to completed output directories');p.add_argument('--validate-base',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args()
    root=a.project.resolve(); reuse=json.loads(a.reuse.read_text()) if a.reuse else {}; env=dict(os.environ,PYTHONPATH=str(REPO)+os.pathsep+str(TOOLS)+os.pathsep+os.environ.get('PYTHONPATH',''),OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    def run(script,args,log=None):
        cmd=[sys.executable,'-u',str(TOOLS/script),*map(str,args)];print('[PIPELINE_RUN]',json.dumps(cmd),flush=True)
        if log:
            with log.open('a') as f: subprocess.run(cmd,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        else: subprocess.run(cmd,cwd=REPO,env=env,check=True)
    if a.selftest:
        for s in ('backbone','full_integer','robust_sync','adaptive_densify','multihop_densify','dense_backbone','finalize','datum','validate'):run('regional_'+s+'.py',['--selftest'])
        return
    if not (root/'plan.json').exists():
        if not a.config: p.error('--config required for a new project')
        run('plan_hengshui_regional.py',['--config',a.config.resolve(),'--out',root])
    lock=(root/'.pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    work=root/'pipeline_v1';work.mkdir(exist_ok=True)
    if reuse.get('frontend'):
        if Path(reuse['frontend']).resolve()!=root/'frontend':raise ValueError('frontend must be project/frontend')
        plan=json.loads((root/'plan.json').read_text());tiles=list((root/'tiles').glob('tile_*.json'))
        if len(tiles)!=plan['tiles'] or any(not (root/'frontend'/t.stem/'done.json').is_file() or not (root/'frontend'/t.stem/'native/observations.h5').is_file() for t in tiles):raise ValueError('incomplete reused frontend')
    else:run('run_hengshui_regional.py',['--project',root,'--workers',a.workers],work/'frontend.log')
    stages={}; fingerprints={}; code=hashlib.sha256(b''.join(f.read_bytes() for f in sorted(TOOLS.glob('regional_*.py')))+b''.join(f.read_bytes() for f in sorted((REPO/'pystamps').rglob('*.py')))).hexdigest()
    def stage(name,deps,extra=(),outputs=(),resume=False):
        out=Path(reuse[name]).resolve() if name in reuse else work/name
        required=('summary.json',*outputs); marker=work/(name+'.done.json'); key={'code':code,'args':list(map(str,extra)),'deps':{d:[str(stages[d]),(stages[d]/'summary.json').stat().st_mtime_ns] for d in deps},'frontend':(root/'frontend').stat().st_mtime_ns}
        if name in reuse:
            if not all((out/f).is_file() for f in required):raise ValueError('incomplete explicit reuse: '+name)
        elif marker.exists() and json.loads(marker.read_text())==key and all((out/f).is_file() for f in required):pass
        else:
            if out.exists() and (not resume or marker.exists()):out.rename(out.with_name(out.name+'.old.'+str(time.time_ns())))
            args=['--project',root] if name!='validate' else []
            for d in deps:args+=['--'+d,stages[d]]
            args+=['--out',out,*extra]
            if resume and name in ('full_integer','dense_backbone'):args+=['--resume']
            run('regional_'+name+'.py',args,work/(name+'.log'))
            if not all((out/f).is_file() for f in required):raise RuntimeError('missing outputs '+name)
            tmp=marker.with_suffix('.tmp');tmp.write_text(json.dumps(key));os.replace(tmp,marker)
        stages[name]=out;print('[PIPELINE_STAGE]',name,str(out),flush=True)
    # CLI dependency names differ from stage names.
    stage('backbone',[],outputs=('catalog.npz','medium_2000.npz'))
    stage('full_integer',['backbone'],outputs=('linked_network.npz',),resume=True);stages['full']=stages['full_integer']
    stage('robust_sync',['backbone','full'],outputs=('linked_quality.npz',));stages['robust']=stages['robust_sync']
    stage('adaptive_densify',['backbone','full','robust'],outputs=('linked_network.npz',));stages['adaptive']=stages['adaptive_densify']
    stage('multihop_densify',['backbone','full','adaptive'],outputs=('linked_round4.npz',));stages['multihop']=stages['multihop_densify']
    stage('dense_backbone',['backbone','full','adaptive','multihop'],outputs=('linked_stage3.npz',),resume=True);stages['dense']=stages['dense_backbone']
    stage('physical_aps',['backbone','dense'],outputs=('regional_physical.h5',));stages['physical']=stages['physical_aps']
    stage('finalize',['backbone','dense','physical'],outputs=('timeseries.h5',),resume=True);stages['final']=stages['finalize']
    stage('datum',['backbone','final'],outputs=('timeseries.h5',))
    if a.validate_base:stage('validate',['final'],extra=('--base',a.validate_base.resolve()))
    report={'status':'group_relative_conditional','absolute_datum_complete':False,'validation_target':'component-relative finalize output' if a.validate_base else None,'stages':{k:str(v) for k,v in stages.items()}}
    (work/'summary.json').write_text(json.dumps(report,indent=2));print('[PIPELINE_DONE]',json.dumps(report),flush=True)
if __name__=='__main__':main()
