"""Evaluate an explicitly selected Student checkpoint on val or test."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from student.dataset import StudentSequenceDataset
from student.model import StudentActor
from student.train_bc import run_epoch, sha256, to_device

def command_mapping(checkpoint_args: dict, provenance: dict, use_command: bool):
    if checkpoint_args.get("episode_goal_command"):
        if checkpoint_args.get("command_json"):
            raise ValueError("Checkpoint records two command sources")
        return None
    command_path = checkpoint_args.get("command_json")
    if command_path:
        path = Path(command_path).expanduser()
        if not path.is_absolute() and not path.is_file():
            repo = Path(__file__).resolve().parents[2]
            path = next((candidate for candidate in (repo / path, repo / "ibfm" / path) if candidate.is_file()), path)
        if not path.is_file():
            raise FileNotFoundError(f"Training command JSON is unavailable: {command_path}")
        expected = provenance.get("command_sha256")
        if expected and sha256(path) != expected:
            raise ValueError("Command JSON differs from the one recorded in the checkpoint")
        return json.loads(path.read_text(encoding="utf-8"))
    if provenance.get("command_sha256"):
        raise ValueError("Checkpoint records a command JSON, but its path is missing")
    if use_command:
        return {task: [0.0, 0.0, 0.0] for task in ("push_box", "carry_box", "kick_box")}
    return None


def validate_provenance(args, checkpoint, provenance):
    train_args = provenance.get("arguments", {})
    source = provenance.get("latent_source", train_args.get("latent_source"))
    if source not in {"oracle", "reward"}:
        raise ValueError(f"Unrecognized checkpoint latent_source: {source!r}")
    if train_args.get("latent_source", source) != source:
        raise ValueError("Checkpoint latent_source differs from its training arguments")
    recorded_label_root = train_args.get("label_root")
    recorded_manifest = provenance.get("label_manifest_sha256")
    if source == "reward":
        if not args.label_root:
            raise ValueError("This checkpoint uses reward z; pass its --label-root")
        if not recorded_label_root or not recorded_manifest:
            raise ValueError("Checkpoint provenance lacks its reward-label manifest")
        manifest_path = Path(args.label_root) / "manifest.json"
        if sha256(manifest_path) != recorded_manifest:
            raise ValueError("Reward-label manifest differs from the checkpoint provenance")
    elif args.label_root or recorded_label_root or recorded_manifest:
        raise ValueError("Oracle checkpoint cannot be evaluated with reward-label sidecars")

    saved_config = provenance.get("model_config", {})
    saved_use_command = bool(checkpoint["model_config"].get("use_command", False))
    if saved_use_command != bool(saved_config.get("use_command", False)):
        raise ValueError("Checkpoint model command config is inconsistent")
    if saved_use_command != bool(train_args.get("use_command", False)):
        raise ValueError("Checkpoint command config differs from its training arguments")
    episode_goal_command = bool(train_args.get("episode_goal_command", False))
    if episode_goal_command and not saved_use_command:
        raise ValueError("Episode-goal command checkpoint has use_command disabled")
    if episode_goal_command and train_args.get("command_json"):
        raise ValueError("Checkpoint records two command sources")
    commands = command_mapping(train_args, provenance, saved_use_command)
    command_source = provenance.get("command_source")
    expected_source = (
        "episode_goal_from_reset_pose" if episode_goal_command else
        "external_command_json" if train_args.get("command_json") else
        "task_onehot_zero_displacement" if saved_use_command else "disabled"
    )
    if command_source is not None and command_source != expected_source:
        raise ValueError("Checkpoint command source differs from its training arguments")

    split_dir = Path(args.split_dir)
    split_files = ("split.json", "train.txt", "val.txt", "test.txt")
    current_splits = {name: sha256(split_dir / name) for name in split_files}
    if current_splits != provenance.get("split_sha256"):
        raise ValueError("Evaluation split files differ from the checkpoint provenance")

    dataset_root = Path(args.dataset_root)
    current_data = {path.relative_to(dataset_root).as_posix(): sha256(path) for path in sorted(dataset_root.glob("*/*.h5"))}
    if current_data != provenance.get("dataset_sha256"):
        raise ValueError("HDF5 dataset files differ from the checkpoint provenance")
    return source, commands, episode_goal_command

def action_response(model, dataset, args, device):
    """Compare actions at one fixed observation under two saved z vectors."""
    reference = None
    for batch in dataset.iter_tbptt_batches(args.batch_size, args.chunk_length, shuffle_episodes=False):
        batch = to_device(batch, device)
        for lane, step in batch["valid_mask"].nonzero(as_tuple=False).tolist():
            z = batch["z"][lane, step]
            if reference is None:
                reference = (
                    {key: value[lane, step].reshape(1, 1, *value.shape[2:]) for key, value in batch["observation"].items()},
                    batch["command"][lane, step].reshape(1, 1, -1),
                    z.reshape(1, 1, -1),
                )
                continue
            observation, command, z_a = reference
            if torch.allclose(z, z_a[0, 0]):
                continue
            z_b = z.reshape(1, 1, -1)
            reset = torch.ones((1, 1), dtype=torch.bool, device=device)
            valid = torch.ones_like(reset)
            with torch.inference_mode():
                action_a = model(observation, z_a, command, reset_mask=reset, valid_mask=valid)
                action_b = model(observation, z_b, command, reset_mask=reset, valid_mask=valid)
            difference = (action_a.float() - action_b.float()).flatten()
            return {
                "different_z_found": True,
                "z_l2_difference": float(torch.linalg.vector_norm(z_a.flatten() - z_b.flatten()).cpu()),
                "action_l2_difference": float(torch.linalg.vector_norm(difference).cpu()),
                "action_mean_absolute_difference": float(difference.abs().mean().cpu()),
                "interpretation": "Action-vector response only; this does not establish behavior-level generalization.",
            }
    return {
        "different_z_found": False,
        "interpretation": "No distinct valid z pair was found in this split; no response claim is made.",
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Explicit selected Student checkpoint, normally best.pt")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--label-root")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-length", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(4)

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    provenance = checkpoint.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Checkpoint has no training provenance")
    device = torch.device(args.device)
    model = StudentActor.from_checkpoint(checkpoint_path, device=device)
    latent_source, commands, episode_goal_command = validate_provenance(args, checkpoint, provenance)

    dataset = StudentSequenceDataset(
        args.dataset_root, args.split_dir, args.split,
        label_root=args.label_root, commands_by_task=commands,
        episode_goal_commands=episode_goal_command,
    )
    train_args = provenance.get("arguments", {})
    eval_args = SimpleNamespace(
        batch_size=args.batch_size, chunk_length=args.chunk_length,
        seed=int(train_args.get("seed", 0)), amp=bool(train_args.get("amp", True)),
        shuffle_z=False, max_batches=0,
    )
    metrics = run_epoch(model, dataset, eval_args, device)
    metrics["mae"] = float(np.mean(metrics["joint_mae"]))
    metrics["rmse"] = math.sqrt(metrics["mse"])
    for task_metrics in metrics["tasks"].values():
        task_metrics["mae"] = float(np.mean(task_metrics["joint_mae"]))
        task_metrics["rmse"] = math.sqrt(task_metrics["mse"])

    response = action_response(model, dataset, eval_args, device)
    repo = Path(__file__).resolve().parents[2]
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    git_dirty = subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True).strip()
    result = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256(checkpoint_path),
        "training_git_sha": provenance.get("git_sha"),
        "code_sha": git_sha,
        "code_dirty_status": git_dirty,
        "evaluate_script_sha256": sha256(Path(__file__)),
        "split": args.split,
        "latent_source": latent_source,
        "command_enabled": bool(model.config.use_command),
        "command_source": provenance.get("command_source", "episode_goal_from_reset_pose" if episode_goal_command else None),
        "goal_command_assumption": provenance.get("goal_command_assumption"),
        "checkpoint_selected_explicitly": True,
        "model_selection_performed": False,
        "metrics": metrics,
        "z_action_response": response,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
