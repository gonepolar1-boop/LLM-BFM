import argparse,json,time,runpy,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--method',required=True)
name=parser.parse_args().method
plan=json.loads((here/'training_continuation200_plan.json').read_text())
source=Path(plan['sources'][name]);dest=Path(plan['destinations'][name]).parent
pid=plan['producer_pids'].get(name)
def live():
    if pid is None:return False
    stat=Path('/proc')/str(pid)/'stat'
    return stat.exists() and stat.read_text().split()[2]!='Z'
while live() or not source.is_file():time.sleep(30)
import torch
checkpoint=torch.load(source,map_location='cpu',weights_only=True)
assert checkpoint['completed_epoch']==100 and len(checkpoint['history'])==100
config=checkpoint['training_config']
assert not dest.exists()
ns=runpy.run_path(str(here/'execute_training_v1.py'))
command=[str(root/'.venv/bin/python'),'-u','-m','humanoidverse.train_student_bc','--resume',str(source),'--dataset-roots',*config['dataset_roots'],'--work-dir',str(dest),'--epochs','200','--device','cuda:0']
del checkpoint
required=6144 if config['distillation_method'] in ('feature','fb_value','counterfactual_fb_value') else 4096
ns['run'](command,'train_'+name+'_epochs200',plan['gpus'][name],required)
