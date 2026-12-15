#!/usr/bin/env python3
"""Measure actual named workflow tasks with GNU time; no automatic reruns."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path); p.add_argument('--step',action='append',required=True,help='Repeat in dependency order')
    p.add_argument('--log-dir',type=Path,required=True); p.add_argument('--rerun',action='store_true',help='Explicitly archive and recompute research results')
    a=p.parse_args(); cfg=a.config.expanduser().resolve(); out=a.log_dir.expanduser().resolve()
    if not cfg.is_file(): raise FileNotFoundError(cfg)
    if len(set(a.step))!=len(a.step) or any(not s.replace('.','').replace('_','').isalnum() for s in a.step): raise ValueError('unique named workflow steps required')
    timer=Path('/usr/bin/time')
    if not timer.is_file(): raise RuntimeError('GNU time required at /usr/bin/time')
    out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy(); env.update(LC_ALL='C',GIT_PAGER='cat',PAGER='cat')
    repo=Path(__file__).resolve().parents[1]
    sha=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    report={'commit':sha,'python':sys.executable,'platform':platform.platform(),'cpu_count':os.cpu_count(),
        'config':str(cfg),'config_sha256':hashlib.sha256(cfg.read_bytes()).hexdigest(),'rerun':a.rerun,
        'rss_interpretation':'GNU time maximum resident set size, not simultaneous aggregate process-tree RSS',
        'steps':[]}
    prefix=[sys.executable,'-m','pystamps.cli','process',str(cfg)]
    with (out/'plan.log').open('w') as f: subprocess.run([*prefix,'--plan'],stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
    for i,step in enumerate(a.step,1):
        stem=f'{i:02d}-{step}'; metrics=out/(stem+'.time'); log=out/(stem+'.log')
        argv=[*prefix,'--dostep',step]+(['--rerun'] if a.rerun else [])
        cmd=[str(timer),'-o',str(metrics),'-f','elapsed_sec=%e\nuser_sec=%U\nsystem_sec=%S\nmax_rss_kib=%M\nmajor_faults=%F\nminor_faults=%R\nfilesystem_inputs=%I\nfilesystem_outputs=%O\nexit_code=%x',*argv]
        print('[PROFILE]',step,flush=True); start=time.monotonic()
        skipped=False
        with log.open('w') as f:
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=env,bufsize=1) as proc:
                for line in proc.stdout:
                    print(line,end='',flush=True); f.write(line)
                    skipped|='[SKIP_CURRENT]' in line
                code=proc.wait()
        result={'step':step,'returncode':code,'wall_clock_seconds':time.monotonic()-start,'skipped_current':skipped,'log':str(log),'metrics_file':str(metrics)}
        if metrics.exists():
            for line in metrics.read_text().splitlines():
                k,sep,v=line.partition('=')
                if sep:
                    try: result[k]=float(v)
                    except ValueError: pass
        result['usable_performance_measurement']=code==0 and not skipped
        report['steps'].append(result)
        tmp=out/'profile.json.tmp'; tmp.write_text(json.dumps(report,indent=2)+'\n'); tmp.replace(out/'profile.json')
        if code: raise SystemExit(code)
    print('[PROFILE_REPORT]',out/'profile.json',flush=True)


if __name__=='__main__': main()
