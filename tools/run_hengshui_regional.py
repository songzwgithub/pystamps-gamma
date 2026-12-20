"""REG-02/03: resumable raw GAMMA frontend for every planned window."""
import argparse, concurrent.futures as cf, hashlib, json, os, subprocess, sys, time, fcntl
from pathlib import Path

def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def identity(p):
    s=p.stat(); return [str(p.resolve()),s.st_size,s.st_mtime_ns]
def atomic(p,obj):
    q=p.with_suffix('.tmp'); q.write_text(json.dumps(obj,indent=2)); os.replace(q,p)
def valid(p,key):
    try:
        import h5py
        if (p/'INCOMPLETE').exists() or json.loads((p/'done.json').read_text())['key']!=key:return False
        for f in ['native/observations.h5','solutions.h5','physical.h5']:
            with h5py.File(p/f,'r') as h:
                if not len(h):return False
        return True
    except (OSError,ValueError,KeyError):return False

def task(cfg,root,key,repo):
    p=root/cfg.stem; log=root/(cfg.stem+'.log'); start=time.monotonic()
    if valid(p,key):return cfg.stem,'reused',0
    if p.exists():p.rename(root/(cfg.stem+'.old.'+str(time.time_ns())))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    with log.open('w') as f:
        r=subprocess.run([sys.executable,'-u','-m','pystamps.cli','local-frontend','--config',str(cfg),'--out',str(p)],cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode==0 and (p/'summary.json').is_file() and not (p/'INCOMPLETE').exists():
        atomic(p/'done.json',{'key':key,'seconds':time.monotonic()-start})
        if valid(p,key):return cfg.stem,'complete',time.monotonic()-start
    return cfg.stem,'failed',time.monotonic()-start

def main():
    a=argparse.ArgumentParser();a.add_argument('--project',required=True,type=Path);a.add_argument('--workers',type=int,default=8);a.add_argument('--limit',type=int,default=0);a=a.parse_args();assert a.workers>0 and a.limit>=0
    project=a.project.resolve();repo=Path.cwd();plan=json.loads((project/'plan.json').read_text()); configs=sorted((project/'tiles').glob('tile_*.json'));assert len(configs)==plan['tiles']
    root=project/'frontend';root.mkdir(exist_ok=True);lock=(root/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    n=json.loads(configs[0].read_text())['native'];r=Path(n['rslc_dir']);paths=[Path(n['dem'])]+[r/(d+ext) for d in sorted(set(n['dates']+[n['reference']])) for ext in ('.rslc','.rslc.par')]
    source=[identity(p) for p in paths]; code=[(str(p.relative_to(repo)),hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted((repo/'pystamps').rglob('*.py'))]; base=digest([source,code]); jobs=[(c,digest([base,json.loads(c.read_text())])) for c in configs]
    # Pilot uses geographically dispersed windows; all outputs remain reusable.
    if a.limit and a.limit<len(jobs):jobs=[jobs[i*(len(jobs)-1)//max(1,a.limit-1)] for i in range(a.limit)]
    counts={'complete':0,'reused':0,'failed':0}; failures=[];start=time.monotonic();print('[REG_FRONTEND_START]',json.dumps({'tasks':len(jobs),'workers':a.workers,'root':str(root)}),flush=True)
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        fs={pool.submit(task,c,root,k,repo):c for c,k in jobs}
        for f in cf.as_completed(fs):
            try:name,status,sec=f.result()
            except Exception as e:name,status,sec=fs[f].stem,'failed',0;print('[REG_ERROR]',name,repr(e),flush=True)
            counts[status]+=1
            if status=='failed':failures.append(name)
            done=sum(counts.values());print('[REG_TILE]',json.dumps({'tile':name,'status':status,'seconds':round(sec,2),'done':done,'total':len(jobs)}),flush=True)
    report=dict(counts=counts,failed=failures,seconds=time.monotonic()-start,planned=len(configs),processed=len(jobs),roi_mask_pending=True,regional_sync_pending=True);atomic(root/'run_summary.json',report);print('[REG_FRONTEND_DONE]',json.dumps(report),flush=True);return int(bool(failures))
if __name__=='__main__':sys.exit(main())
