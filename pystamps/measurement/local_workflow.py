"""Resume-safe orchestration of the validated cached physical-tile workflow."""
import hashlib,json,os
from pathlib import Path
from . import local_mosaic,local_pipeline

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def inventory(paths):
    return {str(p):digest(p) for p in sorted(set(map(Path,paths)))}

def atomic(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));os.replace(tmp,p)

def run(config,out,resume=False):
    config=Path(config).resolve();out=Path(out).resolve();cfg=json.loads(config.read_text());base=config.parent
    source=(base/cfg['tiles_source']).resolve();sites=cfg['sites'];inputs=[config]
    for s in sites:
        for j in cfg['tiles'][str(s)]:
            d=source/f'site_{s}_tile_{j}'
            if (d/'INCOMPLETE').exists():raise ValueError(f'Incomplete tile {d}')
            a=d/'native/observations.h5'
            if not a.is_file():a=(base/cfg['archives'][str(s)][str(j)]).resolve()
            inputs.extend([d/'physical.h5',a])
    code=list(Path(__file__).parent.glob('*.py'))
    signature=inventory(inputs+code)
    out.mkdir(parents=True,exist_ok=resume)
    lock=out/'RUNNING.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        state=out/'workflow.json'
        if state.exists():
            if not resume:raise ValueError('Use --resume')
            m=json.loads(state.read_text())
            if m['inputs']!=signature:raise ValueError('Inputs or code changed; use a new output directory')
        else:
            if any(p!=lock for p in out.iterdir()):raise ValueError('Unmanaged output directory')
            m=dict(inputs=signature,stages={});atomic(state,m)
        for name,fn,conf in [('mosaic',local_mosaic.run,config),('aps',local_pipeline.run,out/'mosaic/postprocess.json')]:
            dest=out/name;rec=m['stages'].get(name)
            if rec:
                if (dest/'INCOMPLETE').exists() or inventory([Path(p) for p in rec])!=rec:raise ValueError(f'Invalid cached stage {name}')
                print('[LOCAL_STAGE]',name,'reused',flush=True);continue
            if dest.exists():
                import time
                dest.rename(out/f'{name}.unfinished.{time.time_ns()}')
            fn(conf,dest)
            if (dest/'INCOMPLETE').exists():raise ValueError(f'Incomplete stage {name}')
            if name=='mosaic':
                files=[dest/'postprocess.json']+[dest/f'site_{s}_los.h5' for s in sites]
            else:
                files=[dest/'summary.json']
                for s in sites:
                    q=dest/'quality'/f'site_{s}_summary.json';r=json.loads(q.read_text())
                    if r['status']!='internal_checks_pass':raise ValueError(f'Site {s} requires quality review')
                    files.extend([q,dest/'products'/f'site_{s}_comparison.npz'])
            m['stages'][name]=inventory(files);atomic(state,m)
            print('[LOCAL_STAGE]',name,'complete',flush=True)
        print('[LOCAL_WORKFLOW_DONE]',str(out),flush=True)
    finally:lock.unlink()
