#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from humanoidverse.agents.buffers.student_dataset import StudentDataset
from humanoidverse.agents.student_distillation import FrozenTeacher, checkpoint_sha256

REPO = Path('/data/zhuobuzhen/I-BFM-Code-student-ablation/ibfm')
DATA = REPO / 'data/ibfm_goal_reference_3_v1'
CHECKPOINT = REPO / 'tasks/common/checkpoint_ref/checkpoint'
OUTPUT = REPO / 'runs/student_ablation_v1/evaluation_latents'
SOURCES = {
    'push_box': DATA / 'push_box/episode_7340000.h5',
    'carry_box': DATA / 'carry_box/episode_000000.h5',
    'kick_box': DATA / 'kick_box/episode_000000.h5',
}
FRAME = 500


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


if OUTPUT.exists():
    raise FileExistsError(f'Refusing to overwrite evaluation latent output: {OUTPUT}')
for task, path in SOURCES.items():
    if not path.is_file():
        raise FileNotFoundError(path)
    with h5py.File(path, 'r') as h5:
        if int(h5.attrs['finalized']) != 1 or int(h5.attrs['num_steps']) != 3000:
            raise ValueError(f'{path}: expected finalized 3000-frame episode')
        if str(h5.attrs['task']) != task or int(h5.attrs['seed']) != {
            'push_box': 7340000, 'carry_box': 7340100, 'kick_box': 7340200
        }[task]:
            raise ValueError(f'{path}: task/seed metadata mismatch')

teacher = FrozenTeacher.from_checkpoint(CHECKPOINT, device='cpu')
checkpoint_hash = checkpoint_sha256(CHECKPOINT)
OUTPUT.mkdir(parents=True)
records = []
for task, path in SOURCES.items():
    episode = StudentDataset(episode_paths=[path], teacher_observation=True)[0]
    obs = episode['teacher_observation']
    goal_obs = {key: value[FRAME:FRAME + 1] for key, value in obs.items()}
    with torch.no_grad():
        z = teacher.model.goal_inference(goal_obs)
    z = z.detach().cpu().numpy().astype(np.float32)
    if z.shape != (1, 256) or not np.all(np.isfinite(z)):
        raise ValueError(f'{task}: invalid canonical GoalInference output {z.shape}')
    latent_path = OUTPUT / f'{task}.npy'
    np.save(latent_path, z[0], allow_pickle=False)
    with h5py.File(path, 'r') as h5:
        scene_json = h5.attrs.get('scene_parameters_json', '{}')
        if isinstance(scene_json, bytes):
            scene_json = scene_json.decode('utf-8')
        scene = json.loads(scene_json)
        seed = int(h5.attrs['seed'])
        episode_id = str(h5.attrs['episode_id'])
    records.append({
        'task': task,
        'episode_path': str(path),
        'episode_id': episode_id,
        'episode_seed': seed,
        'frame_index_zero_based': FRAME,
        'h5_sha256': sha256(path),
        'latent_path': str(latent_path),
        'latent_sha256': sha256(latent_path),
        'latent_shape': [256],
        'latent_dtype': 'float32',
        'latent_l2_norm': float(np.linalg.norm(z[0])),
        'scene_seed': scene.get('scene_seed', seed),
    })

manifest = {
    'schema_version': 1,
    'evaluation_only': True,
    'included_in_training_episodes': False,
    'included_in_counterfactual_bank': False,
    'latent_source_family': 'official_teacher_goal_inference',
    'inference_api': 'FrozenTeacher.model.goal_inference',
    'latent_kind': 'canonical_projected_z',
    'logo_prompt_used': False,
    'teacher_checkpoint': str(CHECKPOINT.resolve()),
    'teacher_checkpoint_sha256': checkpoint_hash,
    'selection_rule': 'one predeclared real policy observation at frame 500 (zero-based) per independent task episode; no outcome-based selection',
    'episode_separation': 'independent reference episode seeds; these files are not added to training episode paths; physical state-space disjointness is not asserted',
    'records': records,
}
with (OUTPUT / 'manifest.json').open('x', encoding='utf-8') as stream:
    json.dump(manifest, stream, indent=2, sort_keys=True)
    stream.write('\n')
print(f'Saved {len(records)} evaluation-only canonical GoalInference latents in {OUTPUT}')
