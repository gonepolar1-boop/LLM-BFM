#!/usr/bin/env python3
"""Run the predeclared B behavior conditions after selection_name.json exists."""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path('/data/zhuobuzhen/I-BFM-Code-student-ablation/ibfm')
EVAL_ROOT = ROOT / 'runs/student_ablation_v1/behavior_eval_b_v1'
CONDITIONS = EVAL_ROOT / 'manifest.json'
SELECTION = ROOT / 'runs/student_ablation_v1/evaluation/selection_name.json'
TASK_RUNNER = ROOT / 'runs/student_ablation_v1/execute_evaluation_v1.py'
RESULTS = EVAL_ROOT / 'results'
H5_ROOT = EVAL_ROOT / 'h5'
LAUNCHER = ROOT / 'tasks/push_box/run_interactive.sh'
N_STEPS, DT = 1500, 0.02
FAMILIES = ('locomotion', 'recovery', 'switching')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def slug(value):
    value = re.sub(r'[^A-Za-z0-9_-]+', '_', str(value)).strip('_')
    if not value:
        raise ValueError('empty method/candidate name')
    return value


def resolve_checkpoint(value):
    path = Path(str(value)).expanduser()
    choices = [path] if path.is_absolute() else [ROOT / path, EVAL_ROOT / path]
    for candidate in choices:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f'selected checkpoint not found: {value}')


def selected_methods():
    if not SELECTION.is_file():
        raise FileNotFoundError(f'Waiting for root decision: {SELECTION}')
    data = json.loads(SELECTION.read_text(encoding='utf-8'))
    selected = data.get('selected_by_method')
    if not isinstance(selected, dict) or len(selected) != 7:
        raise ValueError('selection_name.json must contain seven selected_by_method entries')
    rows = []
    for method, item in sorted(selected.items()):
        candidate = item.get('candidate')
        checkpoint = resolve_checkpoint(item.get('checkpoint') or item.get('checkpoint_path'))
        expected_sha = str(item.get('checkpoint_sha256') or '')
        if not candidate or len(expected_sha) != 64 or sha(checkpoint) != expected_sha:
            raise ValueError(f'{method}: selected checkpoint SHA or candidate mismatch')
        action_target = item.get('action_target')
        if action_target not in ('raw_action', 'current_action'):
            raise ValueError(f'{method}: invalid action_target {action_target}')
        rows.append({'method': str(method), 'candidate': str(candidate), 'checkpoint': str(checkpoint),
                     'checkpoint_sha256': expected_sha, 'action_target': action_target,
                     'policy_key': f"{slug(method)}__{slug(candidate)}"})
    return rows, data


def wrap_deg(value):
    return (value + 180.0) % 360.0 - 180.0


def metrics_from_csv(path, schedule, family, fall_time):
    with Path(path).open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != N_STEPS:
        raise ValueError(f'{path}: expected {N_STEPS} rows, got {len(rows)}')
    def col(name):
        return np.asarray([float(row[name]) for row in rows], dtype=np.float64)
    root_x, root_y = col('root_x'), col('root_y')
    box_x, box_y = col('box_x'), col('box_y')
    root_xy = np.column_stack((root_x, root_y))
    delta = np.diff(root_xy, axis=0, prepend=root_xy[:1])
    root_speed = np.linalg.norm(delta, axis=1) / DT
    upright = (col('root_height_m') > 0.6) & (col('pelvis_up_z') > 0.85)
    metrics = {
        'final_1s_upright_fraction': float(upright[-50:].mean()),
        'robot_xy_displacement_m': float(np.linalg.norm(root_xy[-1] - root_xy[0])),
        'object_xy_displacement_m': float(np.hypot(box_x[-1] - box_x[0], box_y[-1] - box_y[0])),
        'segments': [],
        'recovery_after_forced_fall_s': None,
    }
    start = 0
    for index, segment in enumerate(schedule['segments']):
        end = int(segment['end_step'])
        heading = col('root_heading_deg')[start:end]
        radians = np.deg2rad(heading)
        mean_heading = float(np.rad2deg(np.arctan2(np.sin(radians).mean(), np.cos(radians).mean())))
        heading_change = float(wrap_deg(heading[-1] - heading[0]))
        metrics['segments'].append({
            'index': index, 'name': segment['name'], 'start_step': start, 'end_step': end,
            'mean_heading_deg': mean_heading, 'heading_change_deg': heading_change,
            'mean_abs_heading_rate_deg_s': float(np.abs(wrap_deg(np.diff(heading))).mean() / DT) if len(heading) > 1 else 0.0,
            'mean_robot_planar_speed_mps': float(root_speed[start:end].mean()),
            'mean_object_speed_mps': float(col('object_speed_mps')[start:end].mean()),
            'actual_modes': dict(sorted((mode, sum(r['mode'] == mode for r in rows[start:end]))
                                         for mode in {r['mode'] for r in rows[start:end]})),
        })
        start = end
    if family == 'recovery':
        fall_index = int(round(float(fall_time) / DT))
        for first in range(fall_index, N_STEPS - 49):
            if bool(upright[first:first + 50].all()):
                metrics['recovery_after_forced_fall_s'] = float((first - fall_index) * DT + 1.0)
                break
    return metrics


def read_pair_summary(path, expected_policy, checkpoint=None):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('task') != 'push_box' or data.get('policy') != expected_policy or int(data.get('num_steps', -1)) != N_STEPS:
        raise ValueError(f'invalid 1500-step evaluation summary: {path}')
    if not data.get('initial_state_sha256') or not isinstance(data.get('initial_goal'), list):
        raise ValueError(f'missing initial state/goal pairing metadata: {path}')
    if checkpoint is not None:
        if not data.get('student_checkpoint') or Path(data['student_checkpoint']).resolve() != Path(checkpoint).resolve():
            raise ValueError(f'summary checkpoint mismatch: {path}')
    return {'initial_state_sha256': data['initial_state_sha256'],
            'initial_goal': [float(x) for x in data['initial_goal']],
            'action_mse': data['action_mse']}


def gpu_free_mib(gpu):
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader', '-i', str(gpu)], text=True)
    return int(out.strip().split()[0])


def wait_for_gpu(gpu):
    while True:
        free = gpu_free_mib(gpu)
        if free >= 6000:
            return free
        print(f'[B-eval] GPU{gpu} free={free} MiB; waiting for >=6000 MiB', flush=True)
        time.sleep(30)


def run_one(condition, policy, selected, results_index, data_index, episode_index_path, gpu, render_gpu):
    family, seed = condition['family'], int(condition['seed'])
    policy_key = 'teacher' if selected is None else selected['policy_key']
    folder = RESULTS / family / f"seed_{seed}" / policy_key
    if folder.exists():
        raise FileExistsError(f'refusing existing result folder {folder}')
    folder.parent.mkdir(parents=True, exist_ok=True)
    schedule_path = (EVAL_ROOT / condition['schedule']).resolve()
    if sha(schedule_path) != condition['schedule_sha256']:
        raise ValueError(f'schedule changed after condition freeze: {schedule_path}')
    schedule = json.loads(schedule_path.read_text(encoding='utf-8'))
    video = int(condition['index']) == 0
    env = os.environ.copy()
    for key in list(env):
        if key.startswith('UFO_') or key == 'CUDA_VISIBLE_DEVICES':
            env.pop(key, None)
    h5_root = H5_ROOT / family / policy_key
    evaluation_summary = folder / 'summary.evaluation.json'
    env.update({
        'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'HEADLESS': '1', 'VIEWER': '0', 'MAX_STEPS': str(N_STEPS),
        'SAVE_MP4': '1' if video else '0', 'RENDER_SIZE': '480', 'VIDEO_FPS': '25',
        'VIDEO_LABEL': f"{policy_key} B-{family} seed {seed}",
        'OUTPUT_ROOT': str(folder.parent), 'RECORD_TAG': folder.name,
        'MUJOCO_GL': 'egl', 'MUJOCO_GL_BACKEND': 'egl', 'PYOPENGL_PLATFORM': 'egl',
        'MUJOCO_EGL_DEVICE_ID': str(render_gpu), 'EGL_DEVICE_ID': str(render_gpu),
        'UFO_PUSH_CUDA_VISIBLE_DEVICES': str(gpu), 'UFO_PUSH_DEVICE': 'cuda:0',
        'UFO_POLICY': policy, 'UFO_EVALUATE': '1', 'UFO_TEACHER_COMPARE': '1' if policy == 'student' else '0',
        'UFO_EVALUATION_SUMMARY': str(evaluation_summary),
        'UFO_POST_SUCCESS_STEPS': '3001', 'UFO_BEHAVIOR_FAMILY': family,
        'UFO_BEHAVIOR_SCHEDULE': str(schedule_path), 'UFO_COLLECT_OBJECT_STATE': '1',
        'UFO_D435I_CAPTURE': '1', 'UFO_DATASET_ROOT': str(h5_root),
        'UFO_VIDEO_CAMERA_FOLLOW_ROBOT': '1',
        'UFO_EPISODE_START': str(seed), 'SCENE_SEED': str(condition['scene_seed']),
        'INITIAL_DISTANCE': str(condition['initial_distance']),
        'GOAL_OFFSET_X': str(condition['goal_offset_x']), 'GOAL_OFFSET_Y': str(condition['goal_offset_y']),
    })
    if selected is not None:
        env['UFO_STUDENT_CHECKPOINT'] = selected['checkpoint']
    wait_for_gpu(gpu)
    log_path = RESULTS / 'logs' / f"{family}_{seed}_{policy_key}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = ['bash', str(LAUNCHER), folder.name]
    with log_path.open('w', encoding='utf-8') as log:
        rc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f'rollout failed with rc={rc}; inspect {log_path}')
    summary_pair = read_pair_summary(evaluation_summary, policy,
                                     selected['checkpoint'] if selected else None)
    trace = folder / 'rollout.csv'
    metrics = metrics_from_csv(trace, schedule, family, condition['fall_at_seconds'])
    metrics['same_state_teacher_action_mse'] = summary_pair.get('action_mse')
    h5_path = h5_root / 'push_box' / f'episode_{seed}.h5'
    checkpoint_sha = selected['checkpoint_sha256'] if selected else 'not_applicable'
    method = selected['method'] if selected else 'teacher'
    candidate = selected['candidate'] if selected else 'not_applicable'
    with h5py.File(h5_path, 'r+') as h5:
        if int(h5.attrs['finalized']) != 1 or int(h5.attrs['num_steps']) != N_STEPS or int(h5.attrs['seed']) != seed:
            raise ValueError(f'incomplete or mismatched actual-z H5: {h5_path}')
        if h5['actions/z'].shape != (N_STEPS, 256) or h5['actions/raw_action'].shape[0] != N_STEPS:
            raise ValueError(f'missing actual z/raw action frames: {h5_path}')
        mode_map = json.loads(h5.attrs['mode_mapping'])
        mode_counts = {mode_map[str(int(k))]: int(v) for k, v in zip(*np.unique(h5['mode'][:], return_counts=True))}
        if family == 'recovery':
            fall_index = int(round(float(condition['fall_at_seconds']) / DT))
            rows = np.flatnonzero((h5['discontinuity_kind'][:] & 4) != 0).tolist()
            if rows != [fall_index]:
                raise ValueError(f'forced-F row mismatch for {h5_path}: {rows}, expected {fall_index}')
        h5.attrs.update({
            'data_role': 'evaluation', 'executed_policy': policy, 'executed_method': method,
            'selected_candidate': candidate, 'student_checkpoint_sha256': checkpoint_sha,
            'actions_raw_action_semantics': 'executed_main_policy_output',
            'actions_actor_prompt_semantics': 'frozen_teacher_reference_prompt_at_same_state_and_z',
            'teacher_supervision_label': 0, 'training_inclusion': 0, 'counterfactual_bank_inclusion': 0,
            'initial_state_sha256': summary_pair['initial_state_sha256'],
            'initial_goal_json': json.dumps(summary_pair['initial_goal']),
            'selection_name_sha256': sha(SELECTION),
            'evaluation_condition_manifest_sha256': sha(CONDITIONS),
        })
    result = {
        'family': family, 'condition_index': int(condition['index']), 'seed': seed,
        'data_role': 'evaluation', 'executed_policy': policy, 'policy': policy, 'method': method,
        'candidate': selected['candidate'] if selected else None,
        'student_checkpoint_sha256': checkpoint_sha, 'checkpoint_sha256': selected['checkpoint_sha256'] if selected else None,
        'actions_raw_action_semantics': 'executed_main_policy_output',
            'actions_actor_prompt_semantics': 'frozen_teacher_reference_prompt_at_same_state_and_z', 'teacher_supervision_label': False,
        'training_inclusion': False, 'counterfactual_bank_inclusion': False,
        'action_target': selected['action_target'] if selected else None,
        'schedule_sha256': condition['schedule_sha256'], 'initial_state_sha256': summary_pair['initial_state_sha256'],
        'initial_goal': summary_pair['initial_goal'], 'metrics': metrics,
        'h5_path': str(h5_path), 'h5_sha256': sha(h5_path), 'h5_actual_z_frames': N_STEPS,
        'oracle_recovery_modes': [name for name in mode_map.values() if not name.startswith('behavior_')],
        'mode_counts': mode_counts, 'csv_path': str(trace), 'video_path': str(folder / 'push_box.mp4') if video else None,
    }
    results_index.append(result)
    with episode_index_path.open('a',encoding='utf-8') as out:
        out.write(json.dumps(result,sort_keys=True)+'\n')
    data_index.append({'path': str(h5_path.relative_to(H5_ROOT)), 'task': 'push_box', 'seed': seed,
                       'data_role': 'evaluation', 'executed_policy': policy, 'method': method,
                       'candidate': result['candidate'], 'student_checkpoint_sha256': checkpoint_sha,
                       'actions_raw_action_semantics': 'executed_main_policy_output',
            'actions_actor_prompt_semantics': 'frozen_teacher_reference_prompt_at_same_state_and_z',
                       'training_inclusion': False, 'counterfactual_bank_inclusion': False,
                       'h5_sha256': result['h5_sha256'], 'schedule_sha256': condition['schedule_sha256'],
                       'initial_state_sha256': summary_pair['initial_state_sha256'],
                       'initial_goal': summary_pair['initial_goal']})
    print(f"[B-eval] completed {family}/{seed} {policy_key}; upright={metrics['final_1s_upright_fraction']:.3f}", flush=True)
    return result, summary_pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--families', nargs='+', choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument('--gpu', type=int, required=True, help='CUDA device for policy inference')
    parser.add_argument('--render-gpu', type=int, help='EGL device (defaults to --gpu)')
    args = parser.parse_args()
    if len(set(args.families)) != len(args.families):
        parser.error('--families cannot contain duplicates')
    families = tuple(name for name in FAMILIES if name in args.families)
    family_tag = '-'.join(families)
    render_gpu = args.gpu if args.render_gpu is None else args.render_gpu
    if not CONDITIONS.is_file():
        raise FileNotFoundError(CONDITIONS)
    if not SELECTION.is_file():
        raise SystemExit(f'Not starting: wait for root-selected {SELECTION}')
    selected, selection = selected_methods()
    conditions_doc = json.loads(CONDITIONS.read_text(encoding='utf-8'))
    all_conditions = conditions_doc['conditions']
    conditions = [row for row in all_conditions if row['family'] in families]
    if len(all_conditions) != 30 or len(conditions) != 10 * len(families) or len(selected) != 7:
        raise ValueError('expected ten fixed conditions per selected family and seven selected methods')
    policy_keys = ['teacher'] + [row['policy_key'] for row in selected]
    for family in families:
        if (RESULTS / family).exists():
            raise FileExistsError(f'refusing existing results for selected family {family}')
    existing_h5 = [H5_ROOT / row['family'] / key / 'push_box' / f"episode_{row['seed']}.h5"
                   for key in policy_keys for row in conditions]
    if any(path.exists() for path in existing_h5):
        raise FileExistsError('refusing overwrite of selected B evaluation H5 episodes')
    RESULTS.mkdir(parents=True, exist_ok=True)
    H5_ROOT.mkdir(parents=True, exist_ok=True)
    (RESULTS / f'.worker_{family_tag}').mkdir()
    selection_hash, condition_hash = sha(SELECTION), sha(CONDITIONS)
    runner_sha = sha(TASK_RUNNER) if TASK_RUNNER.is_file() else None
    episode_index_path = RESULTS / f'episodes_{family_tag}.jsonl'
    runs_index_path = RESULTS / f'runs_{family_tag}.jsonl'
    result_path = RESULTS / f'paired_behavior_results_{family_tag}.json'
    h5_manifest_path = H5_ROOT / f'manifest_{family_tag}.json'
    runs, data_files, pairs = [], [], []
    for condition in conditions:
        teacher, teacher_pair = run_one(condition, 'teacher', None, runs, data_files, episode_index_path, args.gpu, render_gpu)
        condition_rows = {'family': condition['family'], 'seed': condition['seed'],
                          'condition_index': int(condition['index']),
                          'teacher': teacher, 'methods': {}}
        for model in selected:
            result, pair = run_one(condition, 'student', model, runs, data_files, episode_index_path, args.gpu, render_gpu)
            if pair['initial_state_sha256'] != teacher_pair['initial_state_sha256']:
                raise ValueError(f"initial-state SHA mismatch for {condition['family']}/{condition['seed']}/{model['method']}")
            if not np.allclose(pair['initial_goal'], teacher_pair['initial_goal'], rtol=0, atol=1e-8):
                raise ValueError(f"initial-goal mismatch for {condition['family']}/{condition['seed']}/{model['method']}")
            numeric = ('final_1s_upright_fraction','robot_xy_displacement_m','object_xy_displacement_m','recovery_after_forced_fall_s')
            result['paired_delta_vs_teacher'] = {key: (None if result['metrics'][key] is None or teacher['metrics'][key] is None
                else float(result['metrics'][key]-teacher['metrics'][key])) for key in numeric}
            result['paired_segment_deltas_vs_teacher'] = [
                {'index': a['index'],'name': a['name'],
                 'mean_heading_deg_delta': float(a['mean_heading_deg']-b['mean_heading_deg']),
                 'heading_change_deg_delta': float(a['heading_change_deg']-b['heading_change_deg']),
                 'mean_robot_planar_speed_mps_delta': float(a['mean_robot_planar_speed_mps']-b['mean_robot_planar_speed_mps']),
                 'mean_object_speed_mps_delta': float(a['mean_object_speed_mps']-b['mean_object_speed_mps'])}
                for a,b in zip(result['metrics']['segments'],teacher['metrics']['segments'])]
            condition_rows['methods'][model['method']] = result
        pairs.append(condition_rows)
        with runs_index_path.open('a',encoding='utf-8') as out:
            out.write(json.dumps(condition_rows,sort_keys=True)+'\n')
    summary={'schema_version':1,'evaluation_only':True,'task_success_not_used':True,
        'selection_name_sha256':selection_hash,'conditions_manifest_sha256':condition_hash,
        'task_runner_sha256_at_run':runner_sha,'selected_by_method':selected,
        'families':list(families),'gpu':args.gpu,'render_gpu':render_gpu,
        'condition_count':len(conditions),'run_count':len(runs),'paired_conditions':pairs,
        'metric_definition':conditions_doc['metrics'],'video_definition':conditions_doc['representative_videos']}
    if sha(SELECTION) != selection_hash:
        raise RuntimeError('selection_name.json changed during B evaluation')
    with result_path.open('x',encoding='utf-8') as out:
        json.dump(summary,out,indent=2,sort_keys=True); out.write('\n')
    data_manifest={'schema_version':1,'evaluation_only':True,'data_role':'evaluation',
        'h5_root':str(H5_ROOT),'families':list(families),'training_inclusion':False,
        'counterfactual_bank_inclusion':False,'actual_z_recorded':True,
        'selection_name_sha256':selection_hash,'conditions_manifest_sha256':condition_hash,'episodes':data_files}
    with h5_manifest_path.open('x',encoding='utf-8') as out:
        json.dump(data_manifest,out,indent=2,sort_keys=True); out.write('\n')
    print(f'[B-eval] complete: {len(conditions)} conditions x 8 policies; families={family_tag}; results={result_path}',flush=True)


if __name__ == '__main__':
    main()
