import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description='Native measurement integration (R1)');s=p.add_subparsers(dest='command',required=True);s.add_parser('selftest');q=s.add_parser('migrate');q.add_argument('--base',type=Path,default=Path.home()/'software/pystamps-v2-validation');q.add_argument('--out',type=Path);q.add_argument('--control',type=Path);q.add_argument('--tiles',type=Path);q.add_argument('--arcs',type=Path);a=p.parse_args()
    from .selftest import run
    run()
    if a.command=='migrate':
        from .store import migrate
        import time
        out=a.out or a.base/('native_measurement_r1_'+time.strftime('%Y%m%d_%H%M%S')+'.h5');migrate(a.base,out,control=a.control,tiles=a.tiles,arcs=a.arcs)
if __name__=='__main__':main()
