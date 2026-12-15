#!/usr/bin/env python3
"""Generate GAMMA 1x1 deterministic star phase manifest (S12)."""
import argparse
import os
from pathlib import Path
from pystamps.io.gamma import import_gamma_project
from pystamps.io.gamma.star_phase import generate_star_phase


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gamma-root',type=Path,required=True)
    p.add_argument('--hgt-full',type=Path,required=True,help='co-registered 1x1 big-endian float32 ellipsoidal height')
    p.add_argument('--valid-mask',type=Path,required=True,help='1x1 byte validity mask: 1 valid, 0 invalid')
    p.add_argument('--geometry-epoch',type=int,required=True,help='zero-based co-registration reference acquisition')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--threads',type=int,default=8); p.add_argument('--check-count',type=int,default=3)
    for key in ('rslc-dir','rslc-tab','itab','diff-dir','mli-dir','dem-dir'): p.add_argument('--'+key,type=Path)
    a=p.parse_args()
    for key in ('rslc_dir','rslc_tab','itab','diff_dir','mli_dir','dem_dir'):
        v=getattr(a,key)
        if v is not None: os.environ['PYSTAMPS_'+key.upper()]=str(v.resolve())
    os.environ['PYSTAMPS_DATA_DIR']=str(a.gamma_root.resolve())
    print('[STAR MANIFEST]',generate_star_phase(import_gamma_project(a.gamma_root),a.hgt_full,a.valid_mask,a.output_dir,geometry_epoch=a.geometry_epoch,threads=a.threads,check_count=a.check_count),flush=True)

if __name__=='__main__': main()
