import argparse,json,time,runpy,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--method',required=True)
parser.add_argument('--plan',required=True)
args=parser.parse_args()
plan=json.loads(Path(args.plan).read_text())
name=args.method
while subprocess.run(['tmux','has-session','-t',plan['producer_sessions'][name]],capture_output=True).returncode==0:
    time.sleep(30)
import torch
source=Path(plan['sources'][name])
checkpoint=torch.load(source,map_location='cpu',weights_only=True)
assert checkpoint['completed_epoch']==plan['source_epoch'] and len(checkpoint['history'])==plan['source_epoch']
config=checkpoint['training_config']
dest=Path(plan['destinations'][name]).parent
assert not dest.exists()
command=[str(root/'.venv/bin/python'),'-u','-m','humanoidverse.train_student_bc','--resume',str(source),'--dataset-roots',*config['dataset_roots'],'--work-dir',str(dest),'--epochs',str(plan['target_epoch']),'--learning-rate',str(plan['learning_rate']),'--num-workers',str(plan['runtime_num_workers'][name]),'--device','cuda:0']
del checkpoint
required=6144 if config['distillation_method'] in ('feature','fb_value','counterfactual_fb_value') else 4096
ns=runpy.run_path(str(here/'execute_training_v1.py'))
ns['run'](command,'train_'+name+'_epochs'+str(plan['target_epoch']),plan['gpus'][name],required)
