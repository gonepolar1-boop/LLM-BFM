#!/usr/bin/env python3
"""Fixed S4 evaluation runner; writes only under runs/student_ablation_v1."""
import argparse,csv,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[2]; RUNS=ROOT/"runs"/"student_ablation_v1"
EVAL=RUNS/"evaluation"; TASKS=("push_box","carry_box","kick_box")
LAUNCH={t:ROOT/"tasks"/t/"run_interactive.sh" for t in TASKS}
def atomic(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n"); os.replace(tmp,path)
def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":"),default=str).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def slug(s):
    v="".join(c if c.isalnum() or c in "-_" else "_" for c in str(s)).strip("_")
    if not v: raise ValueError("empty output name")
    return v
def resolve(value,bases,label):
    if isinstance(value,dict): value=next((value[k] for k in ("path","file","marker","checkpoint","npy") if value.get(k)),None)
    if not value: raise ValueError(f"training_accepted.json missing {label}")
    p=Path(value).expanduser(); choices=[p] if p.is_absolute() else [b/p for b in bases]
    for q in choices:
        if q.exists(): return q.resolve()
    raise FileNotFoundError(f"{label} not found: {value}")
def wait_acceptance():
    paths=(RUNS/"training_accepted.json",ROOT/"runs"/"training_accepted.json")
    while True:
        for p in paths:
            if p.is_file(): return p.resolve(),json.loads(p.read_text())
        print(f"[evaluation] waiting for {paths[0]} (or {paths[1]})",flush=True); time.sleep(30)
def accepted_assets(path,data):
    import torch
    methods=data.get("methods")
    if not isinstance(methods,dict) or not methods: raise ValueError("methods must be a nonempty object")
    bases=(path.parent,RUNS,ROOT); models=[]
    for method,spec in sorted(methods.items()):
        rows=spec.get("candidates") if isinstance(spec,dict) else None
        if not isinstance(rows,list) or not rows: raise ValueError(f"{method}: candidates missing")
        for r in rows:
            name=r.get("name"); cp=resolve(r.get("checkpoint") or r.get("checkpoint_path"),bases,f"{method}.checkpoint")
            if not name or not cp.is_file(): raise FileNotFoundError(cp)
            ck=torch.load(cp,map_location="cpu",weights_only=True)
            target=r.get("action_target") or ck.get("training_config",{}).get("action_target")
            if target not in ("raw_action","current_action"): raise ValueError(f"invalid action_target: {cp}")
            models.append({"method":str(method),"candidate":str(name),"md":slug(method),"cd":slug(name),
                "checkpoint":str(cp),"checkpoint_sha256":sha(cp),"action_target":target})
    zmap=data.get("unseen_z_by_task")
    if not isinstance(zmap,dict): raise ValueError("unseen_z_by_task required")
    unseen={}
    for task in TASKS:
        p=resolve(zmap.get(task),bases,f"unseen_z_by_task.{task}"); z=np.load(p).astype(np.float32)
        if z.size!=256 or not np.isfinite(z).all(): raise ValueError(f"invalid unseen marker: {p}")
        unseen[task]=str(p)
    bank=resolve(data.get("train_z_bank"),bases,"train_z_bank")
    with h5py.File(bank,"r") as f:
        if "z_bank" not in f or f["z_bank"].ndim!=2 or f["z_bank"].shape[1]!=256: raise ValueError(f"invalid z_bank: {bank}")
    return models,unseen,str(bank)
def cases(task,split):
    m=json.loads((RUNS/"scenarios.json").read_text())
    rows=sorted((r for r in m["scenarios"] if r["task"]==task and r["split"]==split),key=lambda r:r["index"])
    if len(rows)!=10 or [r["index"] for r in rows]!=list(range(10)) or any(int(r["max_steps"])!=3000 for r in rows):
        raise ValueError(f"expected ten 3000-step {split}/{task} cases")
    return rows
def read_summary(path,task,policy,candidate=None,sensor=None,zmarker=None):
    try: x=json.loads(Path(path).read_text()); steps=int(x.get("num_steps",-1))
    except (OSError,ValueError,TypeError): return None
    if x.get("task")!=task or x.get("policy")!=policy or steps!=3000 or not x.get("initial_state_sha256") or not isinstance(x.get("initial_goal"),list): return None
    if any(k not in x for k in ("task_success","ever_success","fall","final_object_goal_distance")): return None
    if candidate and Path(x.get("student_checkpoint","")).resolve()!=Path(candidate["checkpoint"]).resolve(): return None
    if sensor is not None and ("sensor_perturbation" not in x or bool(x["sensor_perturbation"])!=sensor): return None
    if zmarker and (x.get("unseen_z_source")!=zmarker or x.get("unseen_z_action_mse") is None): return None
    return x
def output_base(split,task,policy,c=None):
    p=EVAL/split
    p=p/c["md"]/c["cd"] if c else p/policy
    return p/task
def run_folder(base,task,seed,attempt=0):
    tag=f"seed_{seed}"+(f"_attempt{attempt}" if attempt else "")
    return base/(f"random_height_{tag}" if task=="carry_box" else tag),tag
def fingerprints(task):
    files=[LAUNCH[task],ROOT/"humanoidverse/student_rollout.py"]
    files += {"push_box":[ROOT/"tasks/push_box/controller_snapshot/carry_phased_sim2sim.py"],
        "carry_box":[ROOT/"tasks/carry_box/z_aware_height_banded_sim2sim.py",ROOT/"tasks/common/controller_snapshot/carry_base/controller_snapshot/carry_phased_sim2sim.py"],
        "kick_box":[ROOT/"tasks/kick_box/controller_snapshot/carry_phased_sim2sim.py",ROOT/"tasks/kick_box/run_interactive_height_guard_e.sh"]}[task]
    return {str(p.relative_to(ROOT)):sha(p) for p in files if p.is_file()}
def trace_audit(task,trace,log,strict):
    if not Path(trace).is_file() or not Path(log).is_file():
        if strict: raise RuntimeError(f"missing audit trace/log: {trace} {log}")
        return None
    with open(trace,newline="") as f: rows=list(csv.DictReader(f))
    text=Path(log).read_text(errors="replace")
    reloc=[s for s in text.splitlines() if "relocate box" in s.lower() or "box_relocated" in s.lower()]
    changed=[r.get("step") for r in rows if r.get("goal_changed") in ("1","true","True") and r.get("step")!="1"]
    resets=[r.get("step") for r in rows if r.get("reset_requested") in ("1","true","True")]
    audit={"trace":str(trace),"log":str(log),"trace_rows":len(rows),"relocation_events":len(reloc),
        "goal_changes_after_initial":changed,"reset_steps":resets}
    if len(rows)!=3000 or reloc or changed or resets:
        if strict: raise RuntimeError(f"unexpected rollout condition: {audit}")
        return None
    return audit
def attach_conditions(path,split,task,row,policy,c,noisy,video,log,audit,legacy=None):
    x=json.loads(Path(path).read_text()); code=fingerprints(task)
    common={"task":task,"manifest_split":row["split"],"scenario":row,"max_steps":3000,
        "initial_state_sha256":x["initial_state_sha256"],"initial_goal":x["initial_goal"],
        "observed_relocations":0,"relocate_after_complete_seconds":2.0,"relocate_box_offset_xy":[0.0,0.0],"box_drop_force_n":0.0}
    cond={**common,"evaluation_split":split,"controller_fingerprints":code,"policy":policy,
        "checkpoint":c["checkpoint"] if c else None,"checkpoint_sha256":c["checkpoint_sha256"] if c else None,
        "action_target":c["action_target"] if c else None,"teacher_compare":bool(c and c["action_target"]=="raw_action"),
        "d435i_capture":bool(c or video) if legacy is None else "not_recorded","sensor_perturbation":bool(noisy),
        "sensor_seed":int(row["seed"]) if noisy else None,"relocate_env_seconds":2.0 if task!="carry_box" else "parser_default_2.0",
        "legacy_source_audit":legacy,"runtime_audit":audit,"log":str(log) if log else None}
    x["control_condition_sha256"]=digest({**common,"controller_fingerprints":code})
    x["evaluation_conditions"]=cond; x["evaluation_condition_sha256"]=digest(cond); atomic(path,x)
    return x
def old_teacher_source(split,task,row,dest):
    seed=int(row["seed"]); base=RUNS/split/"teacher"/task
    dirs=[base/f"seed_{seed}",base/f"random_height_seed_{seed}"]
    for d in dirs:
        src=d/"summary.evaluation.json"; x=read_summary(src,task,"teacher")
        if not x: continue
        logdir=RUNS/"logs"; short="val" if split=="validation" else split
        logs=([logdir/f"teacher_push_{short}_{seed}.log"] if task=="push_box" else
              [logdir/f"teacher_carry_{short}_seed_{seed}.log"] if task=="carry_box" else
              [logdir/f"teacher_kick_{short}_seed_{seed}.log",logdir/f"teacher_kick_{short}_seed.log"])
        log=next((p for p in logs if p.is_file()),None)
        trace=d/("session.csv" if task=="carry_box" else "rollout.csv")
        audit=trace_audit(task,trace,log,False) if log else None
        if not audit: continue
        audit.update({"source_summary":str(src),"launcher_default_relocate_after_seconds":2.0,
            "launcher_default_relocate_offset_xy":[0.0,0.0],"actual_env_logged":False,
            "assessment":"zero relocation/reset observed; old command environment was not recorded"})
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists(): return None
        shutil.copy2(src,dest)
        out=attach_conditions(dest,split,task,row,"teacher",None,False,False,log,audit,legacy=True)
        return dest,out
    return None
def ensure_teacher(split,task,row,gpu,render_gpu):
    seed=int(row["seed"]); base=output_base(split,task,"teacher")
    for attempt in range(100):
        folder,tag=run_folder(base,task,seed,attempt); p=folder/"summary.evaluation.json"
        x=read_summary(p,task,"teacher")
        if x and x.get("evaluation_condition_sha256"): return p,x
        if folder.exists(): continue
        if attempt==0:
            reused=old_teacher_source(split,task,row,p)
            if reused: return reused
        return launch_case(split,task,row,gpu,render_gpu,"teacher",None,False,split=="test",folder,tag)
    raise RuntimeError(f"no Teacher output path for {task}/{seed}")
def pair_check(s,t,task,seed):
    if s.get("initial_state_sha256")!=t.get("initial_state_sha256"): raise RuntimeError(f"initial SHA mismatch: {task}/{seed}")
    a,b=np.asarray(s["initial_goal"],float),np.asarray(t["initial_goal"],float)
    if a.shape!=b.shape or not np.allclose(a,b,rtol=0,atol=1e-8): raise RuntimeError(f"initial goal mismatch: {task}/{seed}")
    keys=("task","manifest_split","scenario","max_steps","initial_state_sha256","initial_goal","observed_relocations","relocate_after_complete_seconds","relocate_box_offset_xy","box_drop_force_n","controller_fingerprints")
    if digest({k:s["evaluation_conditions"][k] for k in keys})!=digest({k:t["evaluation_conditions"][k] for k in keys}): raise RuntimeError(f"physical condition mismatch: {task}/{seed}")
def launch_case(split,task,row,gpu,render_gpu,policy,c,noisy,test_mode,folder,tag):
    seed=int(row["seed"]); folder.mkdir(parents=True,exist_ok=True)
    evalsplit="test_sensor_noise" if noisy and split=="test" else split
    scene=EVAL/"scenes"/evalsplit/policy
    if c: scene=scene/c["md"]/c["cd"]
    scene=scene/task/f"seed_{seed}"
    video=split=="test" and test_mode and int(row["index"])==0 and not noisy
    summary=folder/"summary.evaluation.json"; env=os.environ.copy()
    for k in list(env):
        if k.startswith("UFO_") or k=="CUDA_VISIBLE_DEVICES": env.pop(k,None)
    env.update({"PYTHONDONTWRITEBYTECODE":"1","HEADLESS":"1","VIEWER":"0","MAX_STEPS":"3000",
        "SAVE_MP4":"1" if video else "0","RENDER_SIZE":"480","VIDEO_FPS":"25",
        "VIDEO_LABEL":f"{policy} {c['method']+'_'+c['candidate']+' ' if c else ''}{evalsplit} {task} seed {seed}",
        "OUTPUT_ROOT":str(folder.parent),"RECORD_TAG":tag,"MUJOCO_GL":"egl","MUJOCO_GL_BACKEND":"egl","PYOPENGL_PLATFORM":"egl",
        "MUJOCO_EGL_DEVICE_ID":str(render_gpu),"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
        "UFO_POLICY":policy,"UFO_EVALUATE":"1","UFO_TEACHER_COMPARE":"1" if c and c["action_target"]=="raw_action" else "0",
        "UFO_EVALUATION_SUMMARY":str(summary),"UFO_SENSOR_PERTURBATION":"1" if noisy else "0",
        "UFO_D435I_CAPTURE":"1" if c or video else "0","GPU_ID":str(gpu),"UFO_CARRY_DEVICE":"cuda:0",
        "UFO_PUSH_DEVICE":"cuda:0","UFO_PUSH_CUDA_VISIBLE_DEVICES":str(gpu),"RELOCATE_AFTER_SECONDS":"2",
        "RELOCATE_BOX_X":"0","RELOCATE_BOX_Y":"0"})
    if c:
        env["UFO_STUDENT_CHECKPOINT"]=c["checkpoint"]
        if test_mode:
            if c["action_target"]!="raw_action": raise RuntimeError(f"selected test needs raw_action: {c['method']}")
            env["UFO_EVALUATION_Z"]=ACCEPTED_UNSEEN[task]; env["UFO_TRAIN_Z_BANK"]=ACCEPTED_BANK
    if noisy: env["UFO_SENSOR_SEED"]=str(seed)
    if task=="carry_box":
        scene.mkdir(parents=True,exist_ok=True)
        env.update({"SCENE_DIR":str(scene),"SCENE_SEED":str(row["scene_seed"]),"HEIGHT_SEED":str(row["height_seed"]),
            "TARGET_HEIGHT":str(row["target_height"]),"ROBOT_BOX_DISTANCE_MIN":str(row["initial_distance_min"]),
            "ROBOT_BOX_DISTANCE_MAX":str(row["initial_distance_max"])})
    else: env.update({"INITIAL_DISTANCE":str(row["initial_distance"]),"GOAL_OFFSET_X":str(row["goal_offset_x"]),"GOAL_OFFSET_Y":str(row["goal_offset_y"])})
    cmd=["bash",str(LAUNCH[task]),tag]
    log=RUNS/"logs"/f"evaluation_{split}_{slug(policy)}_{slug(c['method']+'_'+c['candidate']) if c else 'teacher'}_{task}_{seed}{'_noise' if noisy else ''}.log"
    log.parent.mkdir(parents=True,exist_ok=True)
    with open(log,"w") as f: rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    if rc: raise RuntimeError(f"episode rc={rc}; inspect {log}")
    trace=folder/("session.csv" if task=="carry_box" else "rollout.csv")
    audit=trace_audit(task,trace,log,True)
    x=read_summary(summary,task,policy,c,sensor=noisy if c else None,zmarker=ACCEPTED_UNSEEN[task] if c and test_mode else None)
    if not x: raise RuntimeError(f"missing/invalid 3000-step summary: {summary}")
    x=attach_conditions(summary,evalsplit,task,row,policy,c,noisy,video,log,audit)
    return summary,x
def metrics(rows,pairs):
    def mean(k):
        v=[float(x[k]) for _,x in pairs if x.get(k) is not None]
        return sum(v)/len(v) if v else None
    mse=mean("action_mse")
    return {"schema_version":1,"task":rows[0]["task"],"split":rows[0]["split"],"n":len(pairs),
        "task_success_rate":mean("task_success"),"ever_success_rate":mean("ever_success"),"fall_rate":mean("fall"),
        "mean_completion_time_s":mean("completion_time"),"mean_final_goal_distance_m":mean("final_object_goal_distance"),
        "action_mse":mse,"action_rmse":mse ** 0.5 if mse is not None else None,"mean_episode_action_rmse":mean("action_rmse"),"action_mae":mean("action_mae"),
        "unseen_z_action_mse":mean("unseen_z_action_mse"),"z_response_mse":mean("z_response_mse"),
        "cases":[{"seed":int(r["seed"]),"summary":str(p),"task_success":bool(x["task_success"]),"ever_success":bool(x["ever_success"]),
            "fall":bool(x["fall"]),"completion_time":x["completion_time"],"final_object_goal_distance":x["final_object_goal_distance"],
            "action_mse":x.get("action_mse"),"unseen_z_action_mse":x.get("unseen_z_action_mse"),"z_response_mse":x.get("z_response_mse"),
            "control_condition_sha256":x.get("control_condition_sha256"),"evaluation_condition_sha256":x.get("evaluation_condition_sha256")}
            for r,(p,x) in zip(rows,pairs)]}
def select_by_method(models):
    groups={}
    for c in models: groups.setdefault(c["method"],[]).append(c)
    selected={}; ranking={}
    for method,cs in sorted(groups.items()):
        ranked=[]
        for c in cs:
            ms=[]
            for task in TASKS:
                p=EVAL/"validation"/c["md"]/c["cd"]/task/"metrics.json"
                if not p.is_file(): return None
                m=json.loads(p.read_text())
                if m.get("schema_version")!=1 or (m.get("task"),m.get("split"),m.get("method"),m.get("candidate"),m.get("checkpoint_sha256"),m.get("n"))!=(task,"validation",method,c["candidate"],c["checkpoint_sha256"],10) or len(m.get("cases",[]))!=10: return None
                if any(not q.get("control_condition_sha256") or not q.get("evaluation_condition_sha256") for q in m["cases"]): return None
                ms.append(m)
            if any(m.get(k) is None for m in ms for k in ("task_success_rate","fall_rate","mean_final_goal_distance_m")): return None
            score=(-sum(m["task_success_rate"] for m in ms)/3,sum(m["fall_rate"] for m in ms)/3,
                sum(m["mean_final_goal_distance_m"] for m in ms)/3,c["candidate"])
            ranked.append((score,c,ms))
        ranked.sort(key=lambda q:q[0]); score,c,ms=ranked[0]
        selected[method]={"candidate":c["candidate"],"checkpoint":c["checkpoint"],"checkpoint_sha256":c["checkpoint_sha256"],
            "action_target":c["action_target"],"macro_metrics":{"task_success_rate":-score[0],"fall_rate":score[1],"mean_final_goal_distance_m":score[2]},
            "per_task":{m["task"]:{k:m[k] for k in ("task_success_rate","fall_rate","mean_final_goal_distance_m")} for m in ms}}
        ranking[method]=[{"candidate":q[1]["candidate"],"macro_task_success_rate":-q[0][0],"macro_fall_rate":q[0][1],"macro_final_distance_m":q[0][2]} for q in ranked]
    out={"schema_version":1,"selection_rule":"within each method: macro task_success desc, macro fall asc, macro distance asc, candidate name","selected_by_method":selected,"rankings_by_method":ranking}
    atomic(EVAL/"selection_name.json",out); return out
def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("--task",choices=TASKS,required=True)
    ap.add_argument("--gpu",type=int,required=True); ap.add_argument("--render-gpu",type=int); ap.add_argument("--methods",nargs="+"); args=ap.parse_args()
    global ACCEPTED_UNSEEN,ACCEPTED_BANK
    apath,accepted=wait_acceptance(); models,ACCEPTED_UNSEEN,ACCEPTED_BANK=accepted_assets(apath,accepted)
    all_models=models; all_methods={c["method"] for c in all_models}
    requested=set(args.methods) if args.methods else all_methods
    if "all" in requested: requested=all_methods
    unknown=requested-all_methods
    if unknown: raise ValueError(f"unknown methods: {sorted(unknown)}")
    active_models=[c for c in all_models if c["method"] in requested]
    rgpu=args.gpu if args.render_gpu is None else args.render_gpu; teacher={}
    for split in ("validation","test"):
        rows=cases(args.task,split); items=[]
        for row in rows:
            teacher[(split,int(row["seed"]))]=ensure_teacher(split,args.task,row,args.gpu,rgpu)
            items.append(teacher[(split,int(row["seed"]))])
        tm=metrics(rows,items); atomic(EVAL/split/"teacher"/args.task/"metrics.json",tm)
    for c in active_models:
        rows=cases(args.task,"validation"); items=[]
        for row in rows:
            seed=int(row["seed"]); base=output_base("validation",args.task,"student",c); result=None; path=None
            for attempt in range(100):
                folder,tag=run_folder(base,args.task,seed,attempt); p=folder/"summary.evaluation.json"
                result=read_summary(p,args.task,"student",c,sensor=False)
                if result and result.get("evaluation_condition_sha256"): path=p; break
                if folder.exists(): continue
                path,result=launch_case("validation",args.task,row,args.gpu,rgpu,"student",c,False,False,folder,tag); break
            if not result: raise RuntimeError(f"no Student val result: {c['method']}/{c['candidate']}/{seed}")
            pair_check(result,teacher[("validation",seed)][1],args.task,seed); items.append((path,result))
        m=metrics(rows,items); m.update({"method":c["method"],"candidate":c["candidate"],"checkpoint":c["checkpoint"],
            "checkpoint_sha256":c["checkpoint_sha256"],"action_target":c["action_target"]})
        atomic(EVAL/"validation"/c["md"]/c["cd"]/args.task/"metrics.json",m)
    while True:
        selection=select_by_method(all_models)
        if selection: break
        print(f"[evaluation] waiting for all task validations; task={args.task}",flush=True); time.sleep(30)
    bad=[m for m,s in selection["selected_by_method"].items() if m in requested and s["action_target"]!="raw_action"]
    if bad: raise RuntimeError(f"selected methods require raw_action for unseen-Z: {bad}")
    for method,sel in sorted(selection["selected_by_method"].items()):
        if method not in requested: continue
        c=next(x for x in models if x["method"]==method and x["candidate"]==sel["candidate"])
        for noisy in (False,True):
            rows=cases(args.task,"test"); items=[]; split="test_sensor_noise" if noisy else "test"
            for row in rows:
                seed=int(row["seed"]); base=output_base(split,args.task,"student",c); result=None; path=None
                for attempt in range(100):
                    folder,tag=run_folder(base,args.task,seed,attempt); p=folder/"summary.evaluation.json"
                    result=read_summary(p,args.task,"student",c,sensor=noisy,zmarker=ACCEPTED_UNSEEN[args.task])
                    if result and result.get("evaluation_condition_sha256"): path=p; break
                    if folder.exists(): continue
                    path,result=launch_case("test",args.task,row,args.gpu,rgpu,"student",c,noisy,True,folder,tag); break
                if not result: raise RuntimeError(f"no test result: {method}/{seed}/noise={noisy}")
                pair_check(result,teacher[("test",seed)][1],args.task,seed); items.append((path,result))
            m=metrics(rows,items); m.update({"method":method,"candidate":c["candidate"],"checkpoint":c["checkpoint"],
                "checkpoint_sha256":c["checkpoint_sha256"],"action_target":c["action_target"],"sensor_perturbation":noisy,
                "unseen_z_marker":ACCEPTED_UNSEEN[args.task],"training_z_bank":ACCEPTED_BANK})
            atomic(EVAL/split/c["md"]/c["cd"]/args.task/"metrics.json",m)
    print(f"[evaluation] finished {args.task}; shared selections={selection['selected_by_method']}",flush=True)
if __name__=="__main__": main()
