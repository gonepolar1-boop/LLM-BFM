import argparse,json,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True)
args=parser.parse_args()
plan=json.loads((here/'cf360_exact_shards_v2.json').read_text())
row=plan['shards'][args.shard]
ns=runpy.run_path(str(here/'execute_training_v1.py'))
ns['run'](row['command'],'prepare_cf360_exact_shard'+str(args.shard),row['gpu'],4096)
