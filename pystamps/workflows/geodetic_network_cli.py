"""S02 command; the managed application consumes S01's HDF5 output."""
from pystamps.runtime.resources import ResourceBudget

OPTIONS=('reference_height_m','reference_epoch','min_observations','max_condition','min_redundancy','max_tree_trials','min_consensus_gap','bridge_policy','alpha','scratch_dir','temporal_qc','temporal_alpha','temporal_max_cycles','temporal_min_gap')
REQUIRED=('reference_height_m','reference_epoch')

def register_network_commands(subparsers):
    p=subparsers.add_parser('geodetic-network',help='S02 integer consistency and shared-reference physical GLS')
    p.add_argument('--arcs',required=True); p.add_argument('--output',required=True)
    p.add_argument('--reference-height-m',required=True,type=float); p.add_argument('--reference-epoch',required=True,type=int)
    p.add_argument('--min-observations',type=int,default=8); p.add_argument('--max-condition',type=float,default=1e4)
    p.add_argument('--min-redundancy',type=int,default=1); p.add_argument('--max-tree-trials',type=int,default=128)
    p.add_argument('--min-consensus-gap',type=int,default=1); p.add_argument('--bridge-policy',choices=('reject','allow'),default='reject')
    p.add_argument('--alpha',type=float,default=0.01); p.add_argument('--scratch-dir')
    p.add_argument('--temporal-qc',choices=('off','diagnose','reject'),default='diagnose')
    p.add_argument('--temporal-alpha',type=float,default=.01); p.add_argument('--temporal-max-cycles',type=int,default=2); p.add_argument('--temporal-min-gap',type=float,default=9.)
    p.add_argument('--cpu-threads',type=int); p.add_argument('--work-mib',type=int,default=1024)

def run_network_command(args):
    from pystamps.workflows.geodetic_network import adjust_geodetic_network
    budget=ResourceBudget.detect(cpu_threads=args.cpu_threads,work_bytes=args.work_mib*1024**2)
    opts={k:getattr(args,k) for k in OPTIONS if k!='bridge_policy'}
    adjust_geodetic_network(args.arcs,args.output,budget=budget,allow_bridge_nodes=args.bridge_policy=='allow',**opts)
    return 0
