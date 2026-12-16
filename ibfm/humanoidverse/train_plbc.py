"""Train a multi-task perception-conditioned latent policy over the PL-BC manifest.

Run from ``ibfm`` with ``python -m humanoidverse.train_plbc``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


SELECTION_CRITERION = {
    "name": "stability_progress_v1",
    "eligible_when": "progress > 0",
    "score": "(1-clamp(fall_rate,0,1)) * (0.70*max(progress,0)/(1+abs(progress)) + 0.30*clamp(success_rate,0,1)*I[progress>0])",
    "description": "All finite runs are ranked; runs without progress score zero and remain marked ineligible.",
}
INPUT_NORMALIZATION = {
    "depth": "D435I preprocessing from PL-BC data loader: [T,72,128] -> [T,1,36,64]",
    "proprio": "state[64] concatenated with last_action[29]",
    "actor_observation": "state[64], last_action[29], history_actor[372]",
    "command_dim": 6,
    "latent_radius": 16,
}
CORE_SOURCE_FILES = (
    "ibfm/humanoidverse/train_plbc.py",
    "ibfm/humanoidverse/agents/plbc/model.py",
    "ibfm/humanoidverse/agents/plbc/inversion.py",
    "ibfm/humanoidverse/agents/buffers/plbc.py",
    "ibfm/humanoidverse/plbc_sim2sim.py",
    "ibfm/scripts/prepare_plbc.py",
    "ibfm/humanoidverse/carry_goal_sim2sim.py",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _source_provenance() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    git_head = result.stdout.strip()
    hashes = {}
    for relative_path in CORE_SOURCE_FILES:
        source_path = repo_root / Path(relative_path)
        hashes[relative_path] = _sha256_file(source_path)
    return {"git_head": git_head, "core_source_hashes": hashes}


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state() -> dict[str, Any]:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict[str, Any] | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def _record_identity(record: dict[str, Any]) -> tuple[str, str]:
    return str(record["episode_id"]), str(record["task"])


def _record_signature(record: dict[str, Any]) -> tuple[str, ...]:
    fields = (
        "split", "path", "sha256", "kind", "latent_path", "control_spec_hash", "scene_paths",
        "scene_parameters", "goal_position", "initial_robot_position", "initial_robot_rotation",
    )
    return tuple(json.dumps(record.get(key), sort_keys=True, default=str) for key in fields)


def _record_map(records: list[dict[str, Any]]) -> dict[tuple[str, str], tuple[str, ...]]:
    result = {}
    for record in records:
        key = _record_identity(record)
        if key in result:
            raise ValueError(f"Duplicate episode/task identity in manifest: {key}")
        result[key] = _record_signature(record)
    return result


def _latent_file(record: dict[str, Any], latent_dir: Path) -> Path:
    if record.get("latent_path"):
        path = Path(str(record["latent_path"]))
        return path if path.is_absolute() else latent_dir / path
    return latent_dir / str(record["task"]) / f"{record['episode_id']}.h5"


def _check_source_hashes(records: list[dict[str, Any]], dataset_root: Path) -> dict[str, str]:
    """Rehash train/val source episodes once at startup and match manifest provenance."""
    source_hashes = {}
    for record in records:
        path = Path(str(record["path"])).expanduser()
        if not path.is_absolute():
            path = dataset_root / path
        actual_hash = _sha256_file(path.resolve())
        if actual_hash != str(record.get("sha256", "")):
            raise ValueError(f"Source HDF5 hash mismatch for {record.get('episode_id')}: {path}")
        source_hashes[f"{record.get('split')}/{record.get('task')}/{record.get('episode_id')}"] = actual_hash
    return source_hashes


def _check_latent_labels(
    records: list[dict[str, Any]],
    latent_dir: Path,
    checkpoint_hash: str,
    physical_control_hash: str,
) -> dict[str, str]:
    """Bind train/val labels to the exact frozen checkpoint, mapping, and source data."""
    latent_hashes = {}
    for record in records:
        path = _latent_file(record, latent_dir)
        with h5py.File(path, "r") as labels:
            saved_checkpoint = labels.attrs["checkpoint_hash"]
            saved_mapping = labels.attrs["control_spec_hash"]
            saved_source = labels.attrs["source_sha256"]
            if str(saved_checkpoint) != checkpoint_hash:
                raise ValueError(f"Latent BFM0 checkpoint hash mismatch for {record['episode_id']}: {path}")
            if str(saved_mapping) != physical_control_hash:
                raise ValueError(f"Latent control mapping hash mismatch for {record['episode_id']}: {path}")
            if str(saved_source) != str(record.get("sha256", "")):
                raise ValueError(f"Latent source data hash mismatch for {record['episode_id']}: {path}")
        latent_hashes[f"latent/{record.get('split')}/{record.get('task')}/{record.get('episode_id')}"] = _sha256_file(path)
    return latent_hashes


def _validate_source(
    checkpoint: dict[str, Any],
    records: list[dict[str, Any]],
    manifest_hash: str,
    dataset_root: Path,
    control_spec_hash: str,
    data_hashes: dict[str, str],
    allow_train_extension: bool,
) -> bool:
    if checkpoint.get("control_spec_hash") != control_spec_hash:
        raise ValueError("Control mapping changed from the checkpoint")
    old_root = checkpoint.get("dataset_root")
    if old_root and Path(old_root).resolve() != dataset_root.resolve():
        raise ValueError("Dataset root changed from the checkpoint")
    for key, value in checkpoint.get("data_hashes", {}).items():
        if data_hashes.get(key) != value:
            raise ValueError(f"Previously recorded source/latent data hash changed or disappeared: {key}")
    if checkpoint.get("manifest_sha256") == manifest_hash:
        return False
    if not allow_train_extension:
        raise ValueError("Manifest changed; use --allow-train-extension only for additive DAgger train episodes")
    old_map = _record_map(checkpoint["split_records"])
    current_map = _record_map(records)
    removed = old_map.keys() - current_map.keys()
    changed = {key for key in old_map.keys() & current_map.keys() if old_map[key] != current_map[key]}
    if removed or changed:
        raise ValueError(f"DAgger extension changed existing records: removed={sorted(removed)[:5]}, changed={sorted(changed)[:5]}")
    added = [record for record in records if _record_identity(record) not in old_map]
    if not added or any(record.get("split") != "train" or record.get("kind") != "dagger" for record in added):
        raise ValueError("Only new kind='dagger', split='train' records may be appended")
    return True


def _rebind_extended_checkpoint(
    checkpoint: dict[str, Any], manifest_path: Path, manifest_hash: str, dataset_root: Path,
    records: list[dict[str, Any]], data_hashes: dict[str, str], latent_dir: Path,
) -> dict[str, Any]:
    """Keep old best weights evaluable after a verified train-only manifest extension."""
    source = dict(checkpoint.get("source", {}))
    checkpoint.setdefault("training_manifest_sha256", checkpoint.get("manifest_sha256"))
    source.setdefault("training_manifest_sha256", checkpoint.get("manifest_sha256"))
    source.setdefault("training_data_hashes", checkpoint.get("data_hashes", {}))
    source.update({"manifest_path": str(manifest_path), "manifest_sha256": manifest_hash, "dataset_root": str(dataset_root)})
    checkpoint.update({
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "training_manifest_sha256": manifest_hash,
        "dataset_root": str(dataset_root),
        "latent_dir": str(latent_dir),
        "split_records": _split_snapshot(records),
        "data_hashes": data_hashes,
        "source": source,
    })
    return checkpoint


def _split_snapshot(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = (
        "episode_id", "task", "split", "path", "sha256", "kind", "latent_path", "control_spec_hash",
        "scene_paths", "scene_parameters", "goal_position", "initial_robot_position", "initial_robot_rotation",
    )
    return [{key: record.get(key) for key in keys} for record in records]


def _forward_train(student: Any, batch: dict[str, torch.Tensor], device: torch.device, amp_enabled: bool) -> torch.Tensor:
    lengths = batch["length"].reshape(-1).long()
    proprio = torch.cat([batch["state"], batch["last_action"]], dim=-1)
    amp_context = torch.autocast("cuda", dtype=torch.bfloat16) if amp_enabled and device.type == "cuda" else nullcontext()
    with amp_context:
        z, _ = student(batch["depth"], proprio, batch["command"], hidden=None, lengths=lengths.cpu())
    return z.float()


def _losses(
    bfm: Any,
    action_mapping: Any,
    z: torch.Tensor,
    batch: dict[str, torch.Tensor],
    *,
    straight_through: bool,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    action_mask = batch["loss_mask"].bool() & batch["valid_mask"].bool()
    indices = action_mask.flatten().nonzero(as_tuple=False).flatten()
    if not indices.numel():
        raise RuntimeError("Dataset returned a batch without valid action targets")
    actor_obs = {
        "state": batch["state"].reshape(-1, 64).index_select(0, indices),
        "last_action": batch["last_action"].reshape(-1, 29).index_select(0, indices),
        "history_actor": batch["history_actor"].reshape(-1, 372).index_select(0, indices),
    }
    z_action = z.reshape(-1, 256).index_select(0, indices)
    raw = bfm.raw_action(actor_obs, z_action).float()
    q_pred = action_mapping(raw, straight_through=straight_through).float()
    q_target = batch["q_target"].reshape(-1, 29).index_select(0, indices)
    action_loss = (q_pred - q_target).square().mean(dim=-1).mean()

    latent_mask = action_mask & batch["latent_mask"].bool()
    latent_indices = latent_mask.flatten().nonzero(as_tuple=False).flatten()
    if latent_indices.numel():
        z_student = z.reshape(-1, 256).index_select(0, latent_indices)
        z_star = batch["z_star"].reshape(-1, 256).index_select(0, latent_indices)
        latent_loss = (1.0 - F.cosine_similarity(z_student, z_star, dim=-1)).mean()
    else:
        latent_loss = z.sum() * 0.0
    return action_loss, latent_loss, int(indices.numel()), int(latent_indices.numel())


@torch.no_grad()
def _validate_offline(
    student: Any,
    bfm: Any,
    action_mapping: Any,
    records: list[dict[str, Any]],
    dataset_root: Path,
    latent_dir: Path,
    read_episode: Any,
    *,
    device: torch.device,
    sequence_length: int,
    amp_enabled: bool,
    lambda_z: float,
    tasks: tuple[str, ...],
) -> dict[str, Any]:
    student.eval()
    task_rows: dict[str, list[tuple[float, float]]] = {task: [] for task in tasks}
    for record in records:
        episode = read_episode(record, dataset_root, latent_dir=latent_dir)
        valid = episode["valid_mask"]
        hidden = None
        z_parts = []
        # Causal streaming carries hidden state through chunk boundaries. Only
        # the HDF5 episode boundary resets the recurrent state.
        for start in range(0, episode["depth"].shape[0], sequence_length):
            end = min(start + sequence_length, episode["depth"].shape[0])
            chunk = {key: value[start:end].unsqueeze(0).to(device) for key, value in episode.items()}
            proprio = torch.cat([chunk["state"], chunk["last_action"]], dim=-1)
            length = torch.tensor([end - start], dtype=torch.long)
            amp_context = torch.autocast("cuda", dtype=torch.bfloat16) if amp_enabled and device.type == "cuda" else nullcontext()
            with amp_context:
                z_chunk, hidden = student(chunk["depth"], proprio, chunk["command"], hidden=hidden, lengths=length)
            z_parts.append(z_chunk.float().cpu())
        z_pred = torch.cat(z_parts, dim=1).squeeze(0)
        valid_idx = valid.nonzero(as_tuple=False).flatten().to(device)
        if not valid_idx.numel():
            continue
        obs = {
            "state": episode["state"].to(device).index_select(0, valid_idx),
            "last_action": episode["last_action"].to(device).index_select(0, valid_idx),
            "history_actor": episode["history_actor"].to(device).index_select(0, valid_idx),
        }
        q_pred = action_mapping(bfm.raw_action(obs, z_pred.to(device).index_select(0, valid_idx)).float(), straight_through=False).float()
        q_target = episode["q_target"].to(device).index_select(0, valid_idx)
        action_mse = float((q_pred - q_target).square().mean(dim=-1).mean().item())
        latent_valid = (episode["latent_mask"] & valid).nonzero(as_tuple=False).flatten()
        latent_loss = 0.0
        if latent_valid.numel():
            zi = z_pred.index_select(0, latent_valid).to(device)
            zstar = episode["z_star"].to(device).index_select(0, latent_valid.to(device))
            latent_loss = float((1.0 - F.cosine_similarity(zi, zstar, dim=-1)).mean().item())
        task_rows[str(record["task"])].append((action_mse, latent_loss))
    if any(not task_rows[task] for task in tasks):
        missing = [task for task in tasks if not task_rows[task]]
        raise ValueError(f"Validation split has no valid episodes for tasks: {missing}")
    by_task = {
        task: {
            "action_mse": float(np.mean([row[0] for row in task_rows[task]])),
            "latent_cosine_loss": float(np.mean([row[1] for row in task_rows[task]])),
        }
        for task in tasks
    }
    action = float(np.mean([by_task[task]["action_mse"] for task in tasks]))
    latent = float(np.mean([by_task[task]["latent_cosine_loss"] for task in tasks]))
    return {"action_mse": action, "latent_cosine_loss": latent, "total_loss": action + lambda_z * latent, "by_task": by_task}


def _eval_summary(result: dict[str, Any]) -> dict[str, float]:
    summary = result.get("summary", result)
    metrics = {key: float(summary[key]) for key in ("fall_rate", "success_rate", "progress")}
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError(f"Non-finite closed-loop summary: {metrics}")
    return metrics


def _score(metrics: dict[str, float]) -> tuple[bool, float]:
    fall = min(1.0, max(0.0, metrics["fall_rate"]))
    success = min(1.0, max(0.0, metrics["success_rate"]))
    progress = metrics["progress"]
    eligible = progress > 0.0
    bounded_progress = max(progress, 0.0) / (1.0 + abs(progress))
    progress_success = success if eligible else 0.0
    return eligible, (1.0 - fall) * (0.70 * bounded_progress + 0.30 * progress_success)


def _checkpoint(
    *, student: Any, optimizer: Any, scheduler: Any, epoch: int, global_step: int,
    manifest_path: Path, manifest_hash: str, dataset_root: Path, records: list[dict[str, Any]],
    bfm: Any, bfm_identity: dict[str, str], action_mapping: Any, control_spec_hash: str, data_hashes: dict[str, str],
    source_provenance: dict[str, Any], args: argparse.Namespace,
    best_offline: float | None, best_score: float | None, best_closed_loop: Any,
    closed_loop_no_improve: int, offline_no_improve: int,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "git_head": source_provenance["git_head"],
        "core_source_hashes": source_provenance["core_source_hashes"],
        "student_config": dict(student.config),
        "student_metadata": dict(student.metadata),
        "student": student.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "rng_state": _rng_state(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "dataset_root": str(dataset_root),
        "latent_dir": str(args.latent_dir),
        "split_records": _split_snapshot(records),
        **bfm_identity,
        "control_spec_hash": control_spec_hash,
        "data_hashes": data_hashes,
        "source": {
            "manifest_path": str(manifest_path), "manifest_sha256": manifest_hash,
            "training_manifest_sha256": manifest_hash, "dataset_root": str(dataset_root),
            "latent_dir": str(args.latent_dir), "bfm0_model_dir": str(args.bfm0_model_dir),
            "data_hashes": data_hashes,
            **source_provenance,
        },
        "weights": {
            "bfm0_model_dir": str(args.bfm0_model_dir),
            "bfm0_checkpoint_hash": bfm_identity["bfm0_checkpoint_hash"],
            "bfm0_frozen_digest": bfm_identity["bfm0_frozen_digest"],
        },
        "normalization": {
            **INPUT_NORMALIZATION,
            "normalizer_hash": bfm_identity["normalizer_hash"],
            "normalizer_state": {key: value.detach().cpu() for key, value in bfm.normalizer.state_dict().items()},
            "control_spec_hash": control_spec_hash,
            "bfm0_amp": bool(bfm.amp),
        },
        "control_mapping": dict(action_mapping.config),
        "train_config": {
            "optimizer": "AdamW", "scheduler": "CosineAnnealingLR",
            "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
            "batch_size": args.batch_size, "sequence_length": args.sequence_length,
            "burn_in": args.burn_in, "max_epochs": args.epochs,
            "gradient_clip": args.gradient_clip, "lambda_z": args.lambda_z,
            "closed_loop_every": args.closed_loop_every,
            "closed_loop_patience_evals": args.closed_loop_patience_evals,
            "offline_patience_epochs": args.offline_patience_epochs,
            "min_epochs": args.min_epochs,
            "seed": args.seed,
            "eval_max_steps": args.eval_max_steps,
            "native_bank": None if args.native_bank is None else str(args.native_bank),
        },
        "criterion": SELECTION_CRITERION,
        "best_offline_metric": best_offline,
        "closed_loop_best_score": best_score,
        "closed_loop_best_metrics": best_closed_loop,
        "closed_loop_no_improve": closed_loop_no_improve,
        "offline_no_improve_epochs": offline_no_improve,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--bfm0-model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=4728)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sequence-length", type=int, default=128, help="total window length, including burn-in")
    parser.add_argument("--burn-in", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--lambda-z", type=float, default=1.0)
    parser.add_argument("--closed-loop-every", type=int, default=10)
    parser.add_argument("--closed-loop-patience-evals", type=int, default=6)
    parser.add_argument("--offline-patience-epochs", type=int, default=30)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--eval-max-steps", type=int, default=3000)
    parser.add_argument("--native-bank", type=Path)
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument("--resume", nargs="?", const="latest")
    parser.add_argument("--allow-train-extension", action="store_true")
    restart.add_argument("--init-from", type=Path)
    args = parser.parse_args(argv)
    if args.sequence_length <= 0 or args.burn_in < 0 or args.burn_in >= args.sequence_length:
        parser.error("burn-in must be in [0, sequence-length)")
    if args.gradient_clip <= 0 or args.lambda_z < 0:
        parser.error("gradient-clip must be positive; lambda-z must be non-negative")
    if args.closed_loop_every < 0 or args.closed_loop_patience_evals <= 0 or args.offline_patience_epochs <= 0:
        parser.error("closed-loop-every must be non-negative and patience values positive")
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.resume is None and (args.output_dir / "latest.pt").exists():
        raise FileExistsError(f"Output directory already has latest.pt; choose a new run directory or pass --resume: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest = args.manifest.expanduser().resolve()
    args.latent_dir = args.latent_dir.expanduser().resolve()
    args.bfm0_model_dir = args.bfm0_model_dir.expanduser().resolve()
    if args.native_bank is not None:
        args.native_bank = args.native_bank.expanduser().resolve()
    _seed(args.seed)

    from humanoidverse.agents.buffers.plbc import EpisodeDataset, TASKS, load_manifest, read_episode
    from humanoidverse.agents.plbc.model import ActionMapping, FrozenBFM0, PerceptiveLatentPolicy

    manifest = load_manifest(args.manifest)
    if manifest["control_spec"].get("profile") != "g1_29dof_bfm_zero":
        raise ValueError("Run prepare_plbc.py audit in a new directory for BFM0 control")
    records = manifest["records"]
    manifest_hash = _sha256_file(args.manifest)
    dataset_root = Path(manifest["dataset_root"]).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = (args.manifest.parent / dataset_root).resolve()
    control_spec = manifest["control_spec"]
    data_hashes = {
        f"{record.get('split')}/{record.get('task')}/{record.get('episode_id')}": str(record["sha256"])
        for record in records if record.get("sha256")
    }
    train_records = [record for record in records if record.get("split") == "train"]
    val_records = [record for record in records if record.get("split") == "val"]
    for task in TASKS:
        if not any(record.get("task") == task for record in train_records):
            raise ValueError(f"Missing train records for {task}")
        if not any(record.get("task") == task for record in val_records):
            raise ValueError(f"Missing validation records for {task}")
    data_hashes.update(_check_source_hashes(train_records + val_records, dataset_root))

    action_mapping = ActionMapping(control_spec, device=device).to(device)
    control_spec_hash = _hash_json(action_mapping.config)
    if manifest.get("control_spec_hash") != control_spec_hash:
        raise ValueError("Manifest control_spec_hash does not match ActionMapping.config")
    for record in records:
        record_hash = _hash_json(ActionMapping(record["control_spec"], device="cpu").config)
        if record_hash != control_spec_hash or record.get("control_spec_hash") != control_spec_hash:
            raise ValueError(f"Episode {record.get('episode_id')} uses a different physical control mapping")

    bfm = FrozenBFM0(args.bfm0_model_dir, device=device)
    normalizer_hash = bfm.normalizer_digest()
    bfm_identity = {
        "bfm0_checkpoint_hash": bfm.checkpoint_hash,
        "bfm0_frozen_digest": bfm.frozen_digest(),
        "normalizer_hash": normalizer_hash,
    }
    amp_enabled = bool(bfm.amp) and device.type == "cuda"
    data_hashes.update(_check_latent_labels(train_records + val_records, args.latent_dir, bfm.checkpoint_hash, control_spec_hash))
    source_provenance = _source_provenance()

    resume_path = None
    if args.resume is not None:
        resume_path = args.output_dir / "latest.pt" if args.resume == "latest" else Path(args.resume).expanduser().resolve()
    resume_payload = torch.load(resume_path, map_location=device, weights_only=False) if resume_path is not None else None
    init_path = args.init_from.expanduser().resolve() if args.init_from is not None else None
    init_payload = torch.load(init_path, map_location=device, weights_only=False) if init_path is not None else None
    source_payload = resume_payload or init_payload
    manifest_extended = False
    if source_payload is not None:
        if source_payload["bfm0_checkpoint_hash"] != bfm.checkpoint_hash:
            raise ValueError("Frozen BFM0 checkpoint hash differs from source checkpoint")
        if source_payload["normalizer_hash"] != normalizer_hash:
            raise ValueError("BFM0 normalizer hash differs from source checkpoint")
        manifest_extended = _validate_source(
            source_payload, records, manifest_hash, dataset_root, control_spec_hash, data_hashes,
            args.allow_train_extension,
        )
        if resume_payload is not None and Path(resume_payload["latent_dir"]).resolve() != args.latent_dir:
            # A moved run is valid only if every previous label was verified by _validate_source.
            for record in resume_payload["split_records"]:
                if record["split"] in ("train", "val"):
                    key = f"latent/{record['split']}/{record['task']}/{record['episode_id']}"
                    if key not in resume_payload["data_hashes"]:
                        raise ValueError(f"Cannot relocate an unverified latent label: {key}")

    if resume_payload is not None and manifest_extended:
        resume_payload = _rebind_extended_checkpoint(
            resume_payload, args.manifest, manifest_hash, dataset_root, records, data_hashes, args.latent_dir,
        )
        _atomic_save(resume_payload, args.output_dir / "latest.pt")
        for filename in ("best.pt", "best_offline.pt"):
            checkpoint_path = args.output_dir / filename
            if checkpoint_path.is_file():
                prior_best = torch.load(checkpoint_path, map_location=device, weights_only=False)
                _rebind_extended_checkpoint(prior_best, args.manifest, manifest_hash, dataset_root, records, data_hashes, args.latent_dir)
                _atomic_save(prior_best, checkpoint_path)

    student_config = source_payload["student_config"] if source_payload is not None else {"command_dim": 6}
    student = PerceptiveLatentPolicy(**student_config).to(device)
    if source_payload is not None:
        student.load_state_dict(source_payload["student"])
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    start_epoch = 1
    global_step = 0
    best_offline = None
    offline_no_improve = 0
    best_score = None
    best_closed_loop = None
    closed_loop_no_improve = 0
    if resume_payload is not None:
        saved = resume_payload["train_config"]
        current = {
            "optimizer": "AdamW", "scheduler": "CosineAnnealingLR",
            "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
            "batch_size": args.batch_size, "sequence_length": args.sequence_length,
            "burn_in": args.burn_in, "gradient_clip": args.gradient_clip,
            "max_epochs": args.epochs, "lambda_z": args.lambda_z, "closed_loop_every": args.closed_loop_every,
            "closed_loop_patience_evals": args.closed_loop_patience_evals,
            "offline_patience_epochs": args.offline_patience_epochs,
            "min_epochs": args.min_epochs,
            "seed": args.seed,
            "eval_max_steps": args.eval_max_steps,
            "native_bank": None if args.native_bank is None else str(args.native_bank),
        }
        changed = {key: (saved.get(key), value) for key, value in current.items() if saved.get(key) != value}
        if changed:
            raise ValueError(f"Resume training configuration changed: {changed}; use --init-from for a fresh schedule")
        optimizer.load_state_dict(resume_payload["optimizer"])
        scheduler.load_state_dict(resume_payload["scheduler"])
        start_epoch = int(resume_payload["epoch"]) + 1
        global_step = int(resume_payload["global_step"])
        best_offline = resume_payload.get("best_offline_metric")
        offline_no_improve = int(resume_payload.get("offline_no_improve_epochs", 0))
        best_score = resume_payload.get("closed_loop_best_score")
        best_closed_loop = resume_payload.get("closed_loop_best_metrics")
        closed_loop_no_improve = int(resume_payload.get("closed_loop_no_improve", 0))
        _restore_rng(resume_payload.get("rng_state"))

    train_data = EpisodeDataset(
        manifest, split="train", latent_dir=args.latent_dir,
        sequence_length=args.sequence_length, burn_in=args.burn_in,
    )
    sampled_episodes = set()
    task_chunk_counts = Counter()
    for index in range(len(train_data)):
        record = train_data.record_for_index(index)
        sampled_episodes.add(_record_identity(record))
        task_chunk_counts[str(record["task"])] += 1
    missing_episodes = {
        _record_identity(record) for record in train_records
    } - sampled_episodes
    if missing_episodes:
        raise ValueError(f"Train episodes have no valid sequence windows: {sorted(missing_episodes)[:5]}")
    loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, drop_last=False,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    csv_path = args.output_dir / "training.csv"
    jsonl_path = args.output_dir / "training.jsonl"
    fields = [
        "epoch", "global_step", "train_action_mse", "train_latent_cosine_loss", "train_total_loss",
        "val_action_mse", "val_latent_cosine_loss", "val_total_loss", "learning_rate",
        "valid_frames", "frames_per_second", "gpu_peak_gb", "epoch_seconds",
    ]
    if not csv_path.exists() or resume_payload is None:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=fields).writeheader()
    _append_jsonl(jsonl_path, {
        "event": "start", "manifest_path": str(args.manifest), "manifest_sha256": manifest_hash,
        "bfm0_checkpoint_hash": bfm.checkpoint_hash, "normalizer_hash": normalizer_hash,
        "data_hashes": data_hashes, "source_provenance": source_provenance,
        "train_config": vars(args), "criterion": SELECTION_CRITERION,
    })
    print(
        f"PL-BC device={device} tasks={','.join(TASKS)} train_episodes={len(train_records)} "
        f"train_chunks={len(train_data)} task_chunks={dict(task_chunk_counts)} val_episodes={len(val_records)} "
        f"bfm0={bfm.checkpoint_hash[:12]} AMP={amp_enabled}",
        flush=True,
    )

    from humanoidverse.plbc_sim2sim import evaluate_checkpoint

    gradient_checked = False
    for epoch in range(start_epoch, args.epochs + 1):
        student.train()
        epoch_start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        action_sum = latent_sum = 0.0
        action_frames = latent_frames = 0
        for batch in loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items() if isinstance(value, torch.Tensor)}
            optimizer.zero_grad(set_to_none=True)
            z = _forward_train(student, batch, device, amp_enabled)
            if not gradient_checked:
                indices = batch["loss_mask"].flatten().nonzero(as_tuple=False).flatten()[:8]
                obs = {key: batch[key].flatten(0, 1)[indices] for key in ("state", "last_action", "history_actor")}
                comparison = bfm.compare_official_path(obs, z.detach().flatten(0, 1)[indices])
                if not comparison["allclose"]:
                    raise RuntimeError(f"Differentiable BFM0 path differs from official inference: {comparison}")
            action_loss, latent_loss, n_action, n_latent = _losses(bfm, action_mapping, z, batch, straight_through=True)
            loss = action_loss + args.lambda_z * latent_loss
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), args.gradient_clip, error_if_nonfinite=True)
            if not gradient_checked:
                if float(grad_norm) <= 0.0:
                    raise RuntimeError("Student gradient norm is zero on the first training batch")
                if any(parameter.grad is not None for parameter in bfm.parameters()):
                    raise RuntimeError("Frozen BFM0 received a gradient")
                gradient_checked = True
            optimizer.step()
            global_step += 1
            action_sum += float(action_loss.detach().item()) * n_action
            latent_sum += float(latent_loss.detach().item()) * n_latent
            action_frames += n_action
            latent_frames += n_latent
        train_action = action_sum / action_frames
        train_latent = latent_sum / latent_frames if latent_frames else 0.0
        train_total = train_action + args.lambda_z * train_latent
        val = _validate_offline(
            student, bfm, action_mapping, val_records, dataset_root, args.latent_dir, read_episode,
            device=device, sequence_length=args.sequence_length, amp_enabled=amp_enabled,
            lambda_z=args.lambda_z, tasks=tuple(TASKS),
        )
        scheduler.step()
        bfm.audit()
        if best_offline is None or val["action_mse"] < best_offline:
            best_offline = val["action_mse"]
            offline_no_improve = 0
        elif val["action_mse"] < best_offline + 1e-6:
            offline_no_improve = 0
        else:
            offline_no_improve += 1

        epoch_seconds = time.perf_counter() - epoch_start
        fps = action_frames / max(epoch_seconds, 1e-9)
        gpu_peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
        checkpoint_args = dict(
            student=student, optimizer=optimizer, scheduler=scheduler, epoch=epoch,
            global_step=global_step, manifest_path=args.manifest, manifest_hash=manifest_hash,
            dataset_root=dataset_root, records=records, bfm=bfm, bfm_identity=bfm_identity,
            action_mapping=action_mapping, control_spec_hash=control_spec_hash,
            data_hashes=data_hashes, source_provenance=source_provenance, args=args,
            best_offline=best_offline, best_score=best_score,
            best_closed_loop=best_closed_loop, closed_loop_no_improve=closed_loop_no_improve,
            offline_no_improve=offline_no_improve,
        )
        payload = _checkpoint(**checkpoint_args)
        if best_offline == val["action_mse"]:
            payload["selection"] = {"kind": "offline", "metric": best_offline, "validation": val}
            _atomic_save(payload, args.output_dir / "best_offline.pt")

        evaluated = False
        should_evaluate = args.closed_loop_every > 0 and (epoch % args.closed_loop_every == 0 or epoch == args.epochs)
        if should_evaluate:
            latest_path = args.output_dir / "latest.pt"
            _atomic_save(payload, latest_path)
            result = evaluate_checkpoint(
                checkpoint_path=latest_path, manifest_path=args.manifest, split="val",
                output_dir=args.output_dir / "closed_loop" / f"epoch_{epoch:04d}",
                bfm0_model_dir=args.bfm0_model_dir, device=str(device), max_steps=args.eval_max_steps,
                save_video=False, native_bank=args.native_bank,
            )
            evaluated = True
            summary = _eval_summary(result)
            eligible, score = _score(summary)
            improved = best_score is None or score > float(best_score)
            if improved:
                best_score = score
                best_closed_loop = {"eligible": eligible, "summary": summary, "score": score, "result": result}
                closed_loop_no_improve = 0
                best_payload = _checkpoint(**{**checkpoint_args, "best_offline": best_offline, "best_score": best_score, "best_closed_loop": best_closed_loop, "closed_loop_no_improve": closed_loop_no_improve})
                best_payload["selection"] = {"kind": "closed_loop", "eligible": eligible, "score": score, "criterion": SELECTION_CRITERION, "metrics": result}
                _atomic_save(best_payload, args.output_dir / "best.pt")
            else:
                closed_loop_no_improve += 1
            _append_jsonl(jsonl_path, {"event": "closed_loop", "epoch": epoch, "eligible": eligible, "score": score, "improved": improved, "criterion": SELECTION_CRITERION, "result": result})
            print(f"closed_loop epoch={epoch} fall={summary['fall_rate']:.3f} success={summary['success_rate']:.3f} progress={summary['progress']:.4f} eligible={eligible} score={score:.5f}", flush=True)

        row = {
            "epoch": epoch, "global_step": global_step,
            "train_action_mse": train_action, "train_latent_cosine_loss": train_latent, "train_total_loss": train_total,
            "val_action_mse": val["action_mse"], "val_latent_cosine_loss": val["latent_cosine_loss"], "val_total_loss": val["total_loss"],
            "learning_rate": learning_rate, "valid_frames": action_frames, "frames_per_second": fps,
            "gpu_peak_gb": gpu_peak_gb, "epoch_seconds": epoch_seconds,
        }
        with csv_path.open("a", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=fields).writerow(row)
        _append_jsonl(jsonl_path, {"event": "epoch", **row, "val_by_task": val["by_task"]})
        # Save current optimizer, scheduler, RNG and plateau counters after selection updates.
        payload = _checkpoint(**{**checkpoint_args, "best_offline": best_offline, "best_score": best_score, "best_closed_loop": best_closed_loop, "closed_loop_no_improve": closed_loop_no_improve, "offline_no_improve": offline_no_improve})
        payload["val_metrics"] = val
        _atomic_save(payload, args.output_dir / "latest.pt")
        print(
            f"epoch={epoch:03d} action={train_action:.6f} latent={train_latent:.6f} total={train_total:.6f} "
            f"val_action={val['action_mse']:.6f} val_total={val['total_loss']:.6f} lr={learning_rate:.3e} "
            f"frames/s={fps:.1f} gpu_peak={gpu_peak_gb:.2f}GB time={epoch_seconds:.1f}s",
            flush=True,
        )
        if evaluated and epoch >= args.min_epochs and closed_loop_no_improve >= args.closed_loop_patience_evals and offline_no_improve >= args.offline_patience_epochs:
            print("Early stop: closed-loop and offline validation have both plateaued; this does not establish full convergence.", flush=True)
            break

    if args.closed_loop_every == 0:
        print(f"No closed-loop checkpoint was evaluated; offline best: {args.output_dir / 'best_offline.pt'}", flush=True)
    elif (args.output_dir / "best.pt").exists():
        print(f"Best closed-loop checkpoint: {args.output_dir / 'best.pt'} (eligibility is recorded in checkpoint metadata)", flush=True)
    else:
        print(f"No valid closed-loop checkpoint was available; offline best: {args.output_dir / 'best_offline.pt'}", flush=True)


if __name__ == "__main__":
    main()
