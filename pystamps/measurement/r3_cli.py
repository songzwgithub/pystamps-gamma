"""One-command native candidate workflow: RSLC -> R1 observations -> R2 -> R3 QA."""
import argparse,json,time
from pathlib import Path
from .store import emit
from .native_project import prepare
from .acceptance import audit
from .solver import run as solve


def run_project(config,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/'INCOMPLETE').touch();start=time.monotonic()
    archive=prepare(config,out/'prepare');solve(archive,out/'solve',('direct','linked'));result=audit(out/'solve/solutions.h5',out/'quality',compare=config.get('compare'),truth=config.get('truth'),correction=config.get('external_correction'));result.update(seconds=time.monotonic()-start,project=str(out));(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));(out/'INCOMPLETE').unlink();emit('R3_PROJECT_DONE',**result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);a=sub.add_parser('run');a.add_argument('config',type=Path);a.add_argument('--out',type=Path,required=True);a=sub.add_parser('audit');a.add_argument('--solution',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--compare',type=Path);a.add_argument('--truth',type=Path);a.add_argument('--correction',type=Path);sub.add_parser('selftest');args=p.parse_args()
    if args.command=='run':run_project(json.loads(args.config.read_text()),args.out)
    elif args.command=='audit':audit(args.solution,args.out,compare=args.compare,truth=args.truth,correction=args.correction)
    else:
        from .r3_selftest import selftest
        selftest()
if __name__=='__main__':main()
