"""R2 entry point. R1 observation archive remains read-only."""
import argparse
from pathlib import Path
from .r2_selftest import core_tests,full_test
from .solver import run

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path);p.add_argument('--out',type=Path);p.add_argument('--selftest-only',action='store_true');p.add_argument('--core-selftest-only',action='store_true');p.add_argument('--representation',choices=('both','direct','linked'),default='both');a=p.parse_args();core_tests()
    if a.core_selftest_only:return
    full_test()
    if a.selftest_only:return
    if a.archive is None or a.out is None:p.error('--archive and --out required')
    run(a.archive,a.out,('direct','linked') if a.representation=='both' else (a.representation,))
if __name__=='__main__':main()
