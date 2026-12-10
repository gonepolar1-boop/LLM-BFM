import argparse,json,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--task',required=True);parser.add_argument('--gpu',type=int,required=True);parser.add_argument('--candidate',default=str(here/'baseline100_validation_candidate.json'));parser.add_argument('--render-gpu',type=int,default=3)
args=parser.parse_args()
ns=runpy.run_path(str(here/'execute_evaluation_v1.py'))
c=json.loads(Path(args.candidate).read_text())
rows=ns['cases'](args.task,'validation');items=[]
for row in rows:
    teacher_path,teacher=ns['ensure_teacher']('validation',args.task,row,args.gpu,args.render_gpu)
    base=ns['output_base']('validation',args.task,'student',c)
    folder,tag=ns['run_folder'](base,args.task,int(row['seed']),0)
    path=folder/'summary.evaluation.json'
    result=ns['read_summary'](path,args.task,'student',c,sensor=False)
    if result is None:
        if folder.exists():raise FileExistsError(folder)
        path,result=ns['launch_case']('validation',args.task,row,args.gpu,args.render_gpu,'student',c,False,False,folder,tag)
    ns['pair_check'](result,teacher,args.task,int(row['seed']))
    items.append((path,result))
    print(args.task,row['seed'],'success',result['task_success'],'fall',result['fall'],flush=True)
metrics=ns['metrics'](rows,items)
metrics.update(method=c['method'],candidate=c['candidate'],checkpoint=c['checkpoint'],checkpoint_sha256=c['checkpoint_sha256'],action_target='raw_action',evaluation_role='formal_validation_only_no_test')
ns['atomic'](ns['EVAL']/'validation'/c['md']/c['cd']/args.task/'metrics.json',metrics)
print('FINISHED',args.task,metrics['task_success_rate'],flush=True)
