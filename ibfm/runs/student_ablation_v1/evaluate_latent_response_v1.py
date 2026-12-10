#!/usr/bin/env python3
"""Fixed-state, fixed-history action response to canonical and task z."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from humanoidverse.agents.buffers.student_dataset import StudentDataset
from humanoidverse.agents.student import StudentActor
from humanoidverse.agents.student_distillation import FrozenTeacher, checkpoint_sha256

EXPERIMENTS = (
    "baseline270", "depth_aug270", "counterfactual270", "feature270",
    "fb_value270", "counterfactual360", "counterfactual_fb360",
)
TASKS = ("carry_box", "kick_box", "push_box")
CHUNK, STRIDE = 128, 50
RAW_TOL, DELTA_EPS = 1e-5, 1e-6
METRICS = (
    "original_action_mse", "unseen_goal_action_mse", "delta_action_mse",
    "student_delta_l2", "teacher_delta_l2", "delta_cosine",
)
CSV_FIELDS = (
    "experiment_id", "loss_method", "task", "episode_id", "episode_path", "frame_index",
    *METRICS, "teacher_delta_near_zero_excluded", "teacher_raw_label_max_abs",
)


def args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--teacher-model-dir", type=Path, required=True)
    parser.add_argument("--evaluation-latents-dir", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, default=ROOT / "data/ibfm_goal_reference_3_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/student_ablation_v1/z_diagnostic")
    parser.add_argument("--methods", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes():
    files = {
        "diagnostic": Path(__file__).resolve(),
        "student_actor": ROOT / "humanoidverse/agents/student.py",
        "student_dataset": ROOT / "humanoidverse/agents/buffers/student_dataset.py",
        "frozen_teacher": ROOT / "humanoidverse/agents/student_distillation.py",
        "teacher_loader": ROOT / "humanoidverse/agents/load_utils.py",
        "depth_preprocessing": ROOT / "humanoidverse/utils/helpers.py",
    }
    return {name: sha256(path) for name, path in files.items()}


def read_references(root):
    refs = []
    for task in TASKS:
        paths = sorted((root / task).glob("episode_*.h5"))
        if len(paths) != 1:
            raise ValueError(f"{root / task}: expected exactly one reference HDF5")
        path = paths[0].resolve(strict=True)
        with h5py.File(path, "r") as h5:
            stored_task = h5.attrs["task"]
            if isinstance(stored_task, bytes):
                stored_task = stored_task.decode("utf-8")
            if str(stored_task) != task or int(h5.attrs["schema_version"]) != 3 or int(h5.attrs["finalized"]) != 1:
                raise ValueError(f"{path}: expected finalized schema-3 episode for {task}")
            n = int(h5.attrs["num_steps"])
            if n < 1:
                raise ValueError(f"{path}: empty reference")
            episode_id = h5.attrs.get("episode_id", path.stem)
            if isinstance(episode_id, bytes):
                episode_id = episode_id.decode("utf-8")
            refs.append({
                "task": task, "path": str(path), "episode_id": str(episode_id),
                "seed": int(h5.attrs["seed"]), "num_steps": n, "schema_version": 3,
                "sha256": sha256(path),
            })
    return refs


def read_goal_latents(root):
    z, metadata = {}, {}
    for task in TASKS:
        path = (root / f"{task}.npy").resolve(strict=True)
        value = np.load(path, allow_pickle=False)
        if value.shape != (256,) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"{path}: expected finite float32 shape (256,)")
        z[task] = torch.from_numpy(value.copy())
        metadata[task] = {"path": str(path), "sha256": sha256(path), "shape": [256], "dtype": "float32"}
    return z, metadata


def read_selection(path, experiment_ids):
    with path.open(encoding="utf-8") as stream:
        selected_by_method = json.load(stream)["selected_by_method"]
    selected = {}
    for experiment_id in experiment_ids:
        entry = selected_by_method[experiment_id]
        checkpoint = Path(entry["checkpoint"])
        if not checkpoint.is_absolute():
            raise ValueError(f"{experiment_id}: checkpoint must be an absolute path")
        checkpoint = checkpoint.resolve(strict=True)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        actual = sha256(checkpoint)
        if actual != entry["checkpoint_sha256"]:
            raise ValueError(f"{experiment_id}: selected checkpoint SHA256 mismatch")
        selected[experiment_id] = {"path": checkpoint, "sha256": actual}
    return selected


def summarize(rows):
    result = {"sampled_frames": len(rows)}
    for metric in METRICS:
        values = np.asarray([r[metric] for r in rows if r[metric] is not None], dtype=np.float64)
        result[metric] = {
            "count": int(values.size),
            "mean": float(values.mean()) if values.size else None,
            "std": float(values.std()) if values.size else None,
            "median": float(np.median(values)) if values.size else None,
        }
    result["teacher_delta_near_zero_excluded"] = sum(r["teacher_delta_near_zero_excluded"] for r in rows)
    result["teacher_raw_label_max_abs"] = max((r["teacher_raw_label_max_abs"] for r in rows), default=None)
    return result


def measure(experiment_id, checkpoint, dataset, data_indices, refs, goal_z, teacher, device):
    payload = torch.load(checkpoint["path"], map_location="cpu", weights_only=True)
    student = StudentActor.from_config(payload["model_config"])
    student.load_state_dict(payload["student_state_dict"], strict=True)
    student.to(device=device, dtype=torch.float32).eval()
    loss_method = payload["training_config"]["distillation_method"]
    result_rows = {task: [] for task in TASKS}

    for ref in refs:
        task, n = ref["task"], ref["num_steps"]
        episode = dataset[data_indices[ref["path"]]]
        hidden = torch.zeros(student.gru.num_layers, 1, student.gru.hidden_size, device=device)
        with torch.inference_mode():
            for start in range(0, n, CHUNK):
                end = min(start + CHUNK, n)
                obs, memory, hidden_next = student.encode(
                    episode["robot_state"][start:end].unsqueeze(0).to(device),
                    episode["last_action"][start:end].unsqueeze(0).to(device),
                    episode["history_actor"][start:end].unsqueeze(0).to(device),
                    episode["depth"][start:end].unsqueeze(0).to(device),
                    hidden,
                )
                hidden = hidden_next.detach()
                frames = [f for f in range(start, end) if f % STRIDE == 0]
                if not frames:
                    continue
                local = torch.tensor([f - start for f in frames], dtype=torch.long, device=device)
                obs_s, mem_s = obs.index_select(1, local), memory.index_select(1, local)
                z0s = episode["z"][frames].to(device).unsqueeze(0)
                zgs = goal_z[task].to(device).reshape(1, 1, 256).expand(1, len(frames), 256)
                a_s0 = student.action_from_encoding(obs_s, mem_s, z0s)[0]
                a_sg = student.action_from_encoding(obs_s, mem_s, zgs)[0]

                for offset, frame in enumerate(frames):
                    teacher_obs = {
                        key: values[frame].unsqueeze(0).to(device)
                        for key, values in episode["teacher_observation"].items()
                    }
                    z0 = episode["z"][frame].unsqueeze(0).to(device)
                    zg = goal_z[task].to(device).unsqueeze(0)
                    # Batch-one Teacher queries keep raw_action replay within 1e-5.
                    a_t0, a_tg = teacher.action(teacher_obs, z0)[0], teacher.action(teacher_obs, zg)[0]
                    raw_error = float((a_t0 - episode["raw_action"][frame].to(device)).abs().max().item())
                    if not np.isfinite(raw_error) or raw_error > RAW_TOL:
                        raise ValueError(f"{experiment_id}/{task} frame {frame}: raw_action maxabs {raw_error:.9g} > {RAW_TOL:.1e}")

                    ds, dt = a_sg[offset] - a_s0[offset], a_tg - a_t0
                    teacher_norm = float(torch.linalg.vector_norm(dt).item())
                    near_zero = teacher_norm <= DELTA_EPS
                    cosine = None if near_zero else float(
                        F.cosine_similarity(ds[None], dt[None], dim=-1, eps=1e-12).item()
                    )
                    result_rows[task].append({
                        "experiment_id": experiment_id, "loss_method": loss_method, "task": task,
                        "episode_id": ref["episode_id"], "episode_path": ref["path"], "frame_index": frame,
                        "original_action_mse": float((a_s0[offset] - a_t0).square().mean().item()),
                        "unseen_goal_action_mse": float((a_sg[offset] - a_tg).square().mean().item()),
                        "delta_action_mse": float((ds - dt).square().mean().item()),
                        "student_delta_l2": float(torch.linalg.vector_norm(ds).item()),
                        "teacher_delta_l2": teacher_norm, "delta_cosine": cosine,
                        "teacher_delta_near_zero_excluded": near_zero,
                        "teacher_raw_label_max_abs": raw_error,
                    })

    all_rows = [row for task in TASKS for row in result_rows[task]]
    result = {
        "checkpoint_path": str(checkpoint["path"]),
        "checkpoint_sha256": checkpoint["sha256"],
        "loss_method": loss_method,
        "completed_epoch": int(payload["completed_epoch"]),
        "overall": summarize(all_rows),
        "tasks": {task: summarize(result_rows[task]) for task in TASKS},
    }
    del student, payload
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result, all_rows


def main():
    config = args()
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    selection = config.selection.resolve(strict=True)
    teacher_dir = config.teacher_model_dir.resolve(strict=True)
    refs = read_references(config.reference_root.resolve(strict=True))
    goal_z, goal_metadata = read_goal_latents(config.evaluation_latents_dir.resolve(strict=True))
    selected = read_selection(selection, config.methods)

    dataset = StudentDataset(episode_paths=[Path(ref["path"]) for ref in refs], teacher_observation=True)
    data_indices = {str(path): index for index, path in enumerate(dataset.episode_paths)}
    teacher_hash = checkpoint_sha256(teacher_dir)
    teacher = FrozenTeacher.from_checkpoint(teacher_dir, device)
    results, csv_rows = {}, []
    max_raw_error = 0.0
    for experiment_id in config.methods:
        result, rows = measure(
            experiment_id, selected[experiment_id], dataset, data_indices, refs, goal_z, teacher, device
        )
        results[experiment_id] = result
        csv_rows.extend(rows)
        max_raw_error = max(max_raw_error, result["overall"]["teacher_raw_label_max_abs"])
        print(f"{experiment_id}: {result['overall']['sampled_frames']} sampled frames", flush=True)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = config.output_dir / "evaluate_latent_response_v1.csv"
    json_path = config.output_dir / "evaluate_latent_response_v1.json"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)

    document = {
        "schema_version": 1,
        "diagnostic": "fixed_state_fixed_history_z_action_response",
        "interpretation": (
            "Both z values use the same recorded Teacher observation and Student history memory. "
            "This is a fixed-state diagnostic, not a physical counterfactual rollout, closed-loop "
            "evaluation, or generalization claim."
        ),
        "configuration": {
            "chunk_size": CHUNK, "frame_stride": STRIDE, "teacher_raw_label_tolerance": RAW_TOL,
            "teacher_delta_epsilon": DELTA_EPS, "device": str(device),
            "training_reference_mixed_in": False,
        },
        "selection": {"path": str(selection), "sha256": sha256(selection)},
        "teacher_checkpoint": {"path": str(teacher_dir), "sha256": teacher_hash},
        "references": refs,
        "goal_latents": goal_metadata,
        "source_sha256": source_hashes(),
        "teacher_raw_label_alignment": {
            "status": "passed", "max_absolute_error": max_raw_error, "method_frame_checks": len(csv_rows),
        },
        "methods": results,
        "csv_path": str(csv_path.resolve()),
        "csv_rows": len(csv_rows),
    }
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(f"JSON: {json_path}\nCSV: {csv_path}\nrows: {len(csv_rows)}", flush=True)


if __name__ == "__main__":
    main()
