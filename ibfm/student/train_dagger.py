"""Incremental BC entry point for provider-conditioned Student DAgger labels.

This implementation has not been run. Verify the Teacher task-success gate for
the selected ZProvider before interpreting any future DAgger training result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path

import h5py
import numpy as np
import torch

from student.dataset import StudentSequenceDataset
from student.model import StudentActor
from student.train_bc import run_epoch, sha256, write_json


TASKS = ("push_box", "carry_box", "kick_box")
LEGACY_FIXED_ROLE = "T1-fixed-reward-z-student_dagger_v1"
DYNAMIC_PROVIDER_ROLE = "T1-dynamic-provider-z-student_dagger_v1"


def _decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _json_attr(attrs, name):
    value = _decode(attrs[name])
    return json.loads(value) if isinstance(value, str) else value


def _paths_from_checkpoint(cli_value, saved_value, flag):
    value = cli_value or saved_value
    if not value:
        raise ValueError(f"{flag} is required because the BC checkpoint did not record it")
    return Path(value).expanduser().resolve()


def _teacher_checkpoint_hashes(path: Path):
    model_dir = path / "model" if (path / "model" / "model.safetensors").is_file() else path
    combined, weights_hash = hashlib.sha256(), None
    for name in ("config.json", "init_kwargs.json", "model.safetensors"):
        file = model_dir / name
        if file.is_file():
            file_hash = sha256(file)
            combined.update(name.encode("utf-8"))
            combined.update(bytes.fromhex(file_hash))
            if name == "model.safetensors":
                weights_hash = file_hash
    if weights_hash is None:
        raise FileNotFoundError(model_dir / "model.safetensors")
    return combined.hexdigest(), weights_hash


def _dagger_manifest(root: Path, expected_teacher_sha256: str):
    episodes = []
    teacher_ids, teacher_cache = set(), {}
    for task in TASKS:
        for path in sorted((root / task).glob("*.h5")):
            relpath = f"{task}/{path.name}"
            with h5py.File(path, "r") as h5:
                role = str(_decode(h5.attrs.get("role", "")))
                if (_decode(h5.attrs.get("dataset_schema", "")) != "student_dagger_v1"
                        or role not in {LEGACY_FIXED_ROLE, DYNAMIC_PROVIDER_ROLE}
                        or _decode(h5.attrs.get("task", "")) != task
                        or int(h5.attrs.get("finalized", 0)) != 1):
                    raise ValueError(f"Not a finalized student_dagger_v1 sidecar: {path}")
                n = int(h5.attrs["num_steps"])
                if n <= 0 or h5["state"].shape != (n, 64):
                    raise ValueError(f"Invalid DAgger state shape/length: {path}")
                for name, shape in (("last_action", (n, 29)), ("history_actor", (n, 372)),
                                    ("discontinuity", (n,)), ("discontinuity_kind", (n,)),
                                    ("terminated", (n,)), ("truncated", (n,)),
                                    ("actions/z", (n, 256)), ("actions/raw_action", (n, 29)),
                                    ("actions/actor_prompt", (n, 256)), ("command", (n, 6))):
                    if h5[name].shape != shape:
                        raise ValueError(f"Invalid {name} shape in {path}: {h5[name].shape}")
                if h5["depth_mm"].shape != (n, 72, 128):
                    raise ValueError(f"Invalid depth shape in {path}: {h5['depth_mm'].shape}")
                z = np.asarray(h5["actions/z"], dtype=np.float32)
                if z.shape != (n, 256) or not np.isfinite(z).all():
                    raise ValueError(f"Invalid/non-finite DAgger latent sequence: {path}")
                if role == LEGACY_FIXED_ROLE:
                    if not np.array_equal(z, np.broadcast_to(z[0], z.shape)):
                        raise ValueError(f"Legacy fixed-z role has changing z values: {path}")
                    provider_source = str(_decode(h5.attrs.get(
                        "provider_source", "legacy_fixed_z_source_unspecified"))).strip()
                    provider_source = provider_source or "legacy_fixed_z_source_unspecified"
                    provider_type = str(_decode(h5.attrs.get("z_provider_type", "legacy_fixed_z"))).strip()
                    provider_type = provider_type or "legacy_fixed_z"
                    provider_metadata = (
                        _json_attr(h5.attrs, "z_provider_metadata")
                        if "z_provider_metadata" in h5.attrs else None
                    )
                else:
                    provider_source = str(_decode(h5.attrs.get("provider_source", ""))).strip()
                    provider_type = str(_decode(h5.attrs.get("z_provider_type", ""))).strip()
                    if not provider_source or not provider_type:
                        raise ValueError(f"Dynamic z sidecar is missing provider_source/z_provider_type: {path}")
                    provider_metadata = (
                        _json_attr(h5.attrs, "z_provider_metadata")
                        if "z_provider_metadata" in h5.attrs else None
                    )
                command_rows = np.asarray(h5["command"], dtype=np.float32)
                if command_rows.shape != (n, 6) or not np.isfinite(command_rows).all():
                    raise ValueError(f"Invalid/non-finite command sequence in {path}: {command_rows.shape}")
                command = command_rows[0]
                command_varying = not np.array_equal(
                    command_rows, np.broadcast_to(command, command_rows.shape)
                )
                meta_command = np.asarray(_json_attr(h5.attrs, "command"), dtype=np.float32)
                command_source = str(_decode(h5.attrs["command_source"]))
                if (meta_command.shape != (6,) or not np.isfinite(command).all()
                        or command_source not in {"episode_goal_from_reset_pose", "external_override", "task_onehot_zero_displacement"}
                        or not np.array_equal(meta_command, command)):
                    raise ValueError(f"Stored command[0] disagrees with DAgger metadata: {path}")
                checkpoint_ids = _json_attr(h5.attrs, "checkpoint_sha256")
                teacher = checkpoint_ids.get("teacher", {})
                rollout_student = checkpoint_ids.get("student", {})
                teacher_path_value = teacher.get("path")
                teacher_hash = teacher.get("sha256")
                if not teacher_path_value or not teacher_hash:
                    raise ValueError(f"Missing DAgger Teacher checkpoint identity: {path}")
                teacher_path = Path(teacher_path_value).expanduser().resolve()
                teacher_key = str(teacher_path)
                if teacher_key not in teacher_cache:
                    teacher_cache[teacher_key] = _teacher_checkpoint_hashes(teacher_path)
                combined_hash, weights_hash = teacher_cache[teacher_key]
                if str(teacher_hash) != combined_hash or weights_hash != expected_teacher_sha256:
                    raise ValueError(f"DAgger labels use a different/unavailable Teacher checkpoint: {path}")
                teacher_ids.add(combined_hash)
                latent_sha256 = _decode(h5.attrs.get("latent_sha256"))
                if latent_sha256 is None or str(latent_sha256).strip().lower() in {"", "null"}:
                    latent_sha256 = None
                episodes.append({
                    "path": relpath, "sha256": sha256(path), "num_steps": n, "task": task,
                    "command": command.tolist(), "command_source": command_source,
                    "command_varying_within_episode": command_varying,
                    "latent_sha256": str(latent_sha256) if latent_sha256 is not None else None,
                    "z_provider": {"role": role, "type": provider_type, "source": provider_source,
                                   "metadata": provider_metadata},
                    "teacher_checkpoint": {"path": str(teacher_path), "sha256": combined_hash,
                                           "weights_sha256": weights_hash},
                    "rollout_student_checkpoint": rollout_student,
                })
    if not episodes:
        raise ValueError(f"No DAgger sidecars found under {root}")
    if len(teacher_ids) != 1:
        raise ValueError("DAgger episodes were labeled by multiple Teacher checkpoints")
    return episodes


def _write_dagger_split(split_dir: Path, episodes):
    split_dir.mkdir(parents=True, exist_ok=True)
    paths = [item["path"] for item in episodes]
    split = {"paths": {"train": paths, "val": [], "test": []}}
    path = split_dir / "split.json"
    if path.exists():
        if json.loads(path.read_text()) != split:
            raise ValueError("New DAgger episodes require a new run directory, not --resume")
    else:
        write_json(path, split)
    return split


def _record(args, base, model, anchor_root, anchor_split, anchor_labels, dagger_root,
            episodes, split_dir, command_source):
    original = base["provenance"]
    anchor_files = sorted(anchor_root.glob("*/*.h5"))
    dataset_sha = {p.relative_to(anchor_root).as_posix(): sha256(p) for p in anchor_files}
    split_files = {name: sha256(anchor_split / name) for name in
                   ("split.json", "train.txt", "val.txt", "test.txt")}
    label_sha = sha256(anchor_labels / "manifest.json") if anchor_labels else None
    arguments = {**original.get("arguments", {}), **vars(args),
                 "dataset_root": str(anchor_root), "split_dir": str(anchor_split),
                 "label_root": str(anchor_labels) if anchor_labels else None,
                 "latent_source": original.get("latent_source", "oracle"),
                 "use_command": bool(original.get("arguments", {}).get("use_command")),
                 "episode_goal_command": bool(original.get("arguments", {}).get("episode_goal_command")),
                 "command_json": original.get("arguments", {}).get("command_json")}
    arguments = {key: str(value) if isinstance(value, Path) else value for key, value in arguments.items()}
    source_hashes = {path.name: sha256(path) for path in Path(__file__).parent.glob("*.py")}
    repo = Path(__file__).resolve().parents[2]
    return {
        **original,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "git_dirty": subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True).strip(),
        "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda,
        "hostname": platform.node(), "python_version": platform.python_version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(args.device) if torch.device(args.device).type == "cuda" else None,
        "amp_precision": "bfloat16" if args.amp else "float32",
        "implementation_note": "Entry point added; training execution is not asserted by this manifest.",
        "precondition": "Verify the Teacher task-success gate for the selected ZProvider before interpreting DAgger results.",
        "arguments": arguments,
        "model_config": base["model_config"],
        "student_checkpoint": {"path": str(args.student_checkpoint), "sha256": sha256(args.student_checkpoint)},
        "teacher_sha256": original["teacher_sha256"],
        "latent_source": original.get("latent_source"),
        "anchor_latent_source": original.get("latent_source"),
        "latent_source_scope": "latent_source describes the anchor BC checkpoint; DAgger z providers are listed per episode",
        "dataset_sha256": dataset_sha,
        "split_sha256": split_files,
        "label_manifest_sha256": label_sha,
        "command_source": command_source,
        "source_bc_command_source": command_source,
        "command_policy": {
            "dataset_precedence": "HDF5 command sequence overrides CLI command mappings frame by frame",
            "dagger_source": "each sidecar command_source attr; frame-zero command and within-episode variation are recorded per episode",
            "variable_command_within_episode": "preserved and passed to the Student as [B,T,6] chunks",
        },
        "source_sha256": source_hashes,
        "anchor": {
            "dataset_root": str(anchor_root), "split_dir": str(anchor_split),
            "label_root": str(anchor_labels) if anchor_labels else None,
            "dataset_sha256": dataset_sha,
            "split_sha256": split_files,
            "label_manifest_sha256": label_sha,
        },
        "dagger": {
            "dataset_root": str(dagger_root), "split_dir": str(split_dir),
            "split_sha256": sha256(split_dir / "split.json"),
            "split_policy": "all new student_dagger_v1 episodes train-only; no DAgger val/test",
            "z_provider_sources": [
                {"role": role, "type": provider_type, "source": source}
                for role, provider_type, source in sorted({
                    (item["z_provider"]["role"], item["z_provider"]["type"],
                     item["z_provider"]["source"]) for item in episodes
                })
            ],
            "episodes": episodes,
        },
        "validation": "only the fixed original BC val episodes; no test episodes are loaded or evaluated",
        "trainer": {
            "anchor_then_dagger_each_epoch": True, "hidden_state_reset_between_full_runs": True,
            "amp_precision": "bfloat16" if args.amp else "float32", "recurrent_precision": "float32",
        },
    }


def _resume_matches(previous, current):
    keys = ("model_config", "student_checkpoint", "teacher_sha256", "latent_source", "source_bc_command_source",
            "anchor", "dagger", "command_policy", "source_sha256", "validation")
    if any(previous.get(key) != current.get(key) for key in keys):
        raise ValueError("Resume inputs/provenance differ from the saved DAgger run")
    for key in ("batch_size", "chunk_length", "lr", "weight_decay", "gradient_clip", "seed", "amp",
                "device", "min_epochs", "patience"):
        if previous.get("arguments", {}).get(key) != current.get("arguments", {}).get(key):
            raise ValueError(f"Resume {key} differs from the saved DAgger run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-checkpoint", required=True, type=Path,
                        help="Self-contained Student best.pt checkpoint to initialize from")
    parser.add_argument("--dagger-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--anchor-dataset-root", type=Path)
    parser.add_argument("--anchor-split-dir", type=Path)
    parser.add_argument("--anchor-label-root", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=4728)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.set_defaults(max_batches=0, shuffle_z=False)
    args = parser.parse_args()
    if min(args.batch_size, args.chunk_length, args.epochs, args.min_epochs, args.patience) <= 0:
        parser.error("batch size, chunk length, epochs, min epochs and patience must be positive")

    args.student_checkpoint = args.student_checkpoint.expanduser().resolve()
    args.dagger_root = args.dagger_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if (args.output_dir / "latest.pt").exists() and not args.resume:
        parser.error("Use a fresh output directory or pass --resume latest.pt")
    base = torch.load(args.student_checkpoint, map_location="cpu", weights_only=False)
    original = base.get("provenance", {})
    original_args = original.get("arguments", {})
    anchor_root = _paths_from_checkpoint(args.anchor_dataset_root, original_args.get("dataset_root"), "--anchor-dataset-root")
    anchor_split = _paths_from_checkpoint(args.anchor_split_dir, original_args.get("split_dir"), "--anchor-split-dir")
    saved_label_root = original_args.get("label_root")
    anchor_labels = args.anchor_label_root or (Path(saved_label_root).expanduser() if saved_label_root else None)
    anchor_labels = anchor_labels.resolve() if anchor_labels else None
    if bool(anchor_labels) != (original.get("latent_source") == "reward"):
        raise ValueError("Anchor reward-label source differs from the Student checkpoint")
    if original.get("label_manifest_sha256") and (
            anchor_labels is None or sha256(anchor_labels / "manifest.json") != original["label_manifest_sha256"]):
        raise ValueError("Anchor reward-label manifest differs from the Student checkpoint")

    model = StudentActor.from_checkpoint(args.student_checkpoint, device="cpu")
    if base.get("model_config") != original.get("model_config"):
        raise ValueError("Student model config differs from its training provenance")
    expected_source = (
        "episode_goal_from_reset_pose" if original_args.get("episode_goal_command") else
        "external_command_json" if original_args.get("command_json") else
        "task_onehot_zero_displacement" if original_args.get("use_command") else "disabled"
    )
    recorded_source = original.get("command_source") or expected_source
    if (recorded_source != expected_source
            or bool(base["model_config"].get("use_command")) != bool(original_args.get("use_command"))):
        raise ValueError("Student checkpoint command source differs from its recorded arguments")
    expected_data = original.get("dataset_sha256")
    actual_data = {p.relative_to(anchor_root).as_posix(): sha256(p)
                   for p in sorted(anchor_root.glob("*/*.h5"))}
    if expected_data is not None and expected_data != actual_data:
        raise ValueError("Anchor BC dataset differs from the fixed-split Student checkpoint")
    expected_splits = original.get("split_sha256")
    actual_splits = {name: sha256(anchor_split / name) for name in
                     ("split.json", "train.txt", "val.txt", "test.txt")}
    if expected_splits is not None and expected_splits != actual_splits:
        raise ValueError("Anchor BC split files differ from the Student checkpoint")
    command_json = original_args.get("command_json")
    if command_json and original.get("command_sha256") != sha256(Path(command_json)):
        raise ValueError("Anchor command JSON differs from the Student checkpoint")

    args.anchor_dataset_root, args.anchor_split_dir, args.anchor_label_root = anchor_root, anchor_split, anchor_labels
    split_dir = args.output_dir / "dagger_split"
    episodes = _dagger_manifest(args.dagger_root, original["teacher_sha256"])
    _write_dagger_split(split_dir, episodes)
    model.to(args.device)

    commands = json.loads(Path(command_json).read_text(encoding="utf-8")) if command_json else (
        {task: [0, 0, 0] for task in TASKS}
        if original_args.get("use_command") and not original_args.get("episode_goal_command") else None
    )
    episode_goal = bool(original_args.get("episode_goal_command"))
    anchor_train = StudentSequenceDataset(anchor_root, anchor_split, "train", label_root=anchor_labels,
                                          commands_by_task=commands, episode_goal_commands=episode_goal)
    dagger_train = StudentSequenceDataset(args.dagger_root, split_dir, "train")
    val = StudentSequenceDataset(anchor_root, anchor_split, "val", label_root=anchor_labels,
                                 commands_by_task=commands, episode_goal_commands=episode_goal)
    if not len(anchor_train) or not len(dagger_train) or not len(val):
        raise ValueError("Anchor train, DAgger train and fixed original val splits must be nonempty")

    device = torch.device(args.device)
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=5, min_lr=1e-6,
    )
    record = _record(args, base, model, anchor_root, anchor_split, anchor_labels,
                     args.dagger_root, episodes, split_dir, recorded_source)
    record["arguments"] = {key: str(value) if isinstance(value, Path) else value
                           for key, value in record["arguments"].items()}
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    start_epoch, best, stale = 0, float("inf"), 0
    if args.resume:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        _resume_matches(saved["provenance"], record)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch, best, stale = saved["epoch"] + 1, saved["best_val_mse"], saved["stale_epochs"]
        random.setstate(saved["random_state"])
        np.random.set_state(saved["numpy_state"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda" and saved["cuda_rng"]:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
        record["resume_from"] = {"path": str(args.resume), "sha256": sha256(args.resume), "epoch": start_epoch}
        with (output / "resumes.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    else:
        write_json(output / "run.json", record)

    for epoch in range(start_epoch, args.epochs):
        anchor_metrics = run_epoch(model, anchor_train, args, device, optimizer, epoch)
        dagger_metrics = run_epoch(model, dagger_train, args, device, optimizer, epoch)
        validation = run_epoch(model, val, args, device)
        scheduler.step(validation["mse"])
        improved = validation["mse"] < best - max(1e-8, best * 1e-4) if np.isfinite(best) else True
        best, stale = (validation["mse"], 0) if improved else (best, stale + 1)
        item = {"epoch": epoch + 1, "anchor_train": anchor_metrics, "dagger_train": dagger_metrics,
                "original_val": validation, "lr": optimizer.param_groups[0]["lr"], "best_val_mse": best}
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item) + "\n")
        saved = {**model.checkpoint_state(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "epoch": epoch, "best_val_mse": best,
                 "stale_epochs": stale, "provenance": record, "random_state": random.getstate(),
                 "numpy_state": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
        temporary = output / "latest.pt.tmp"
        torch.save(saved, temporary)
        temporary.replace(output / "latest.pt")
        if improved:
            torch.save(saved, output / "best.pt")
        print(json.dumps({"epoch": epoch + 1, "anchor_mse": anchor_metrics["mse"],
                          "dagger_mse": dagger_metrics["mse"], "original_val_mse": validation["mse"],
                          "lr": item["lr"]}), flush=True)
        if epoch + 1 >= args.min_epochs and stale >= args.patience:
            break
    if start_epoch < args.epochs:
        write_json(output / "completion.json", {
            "epochs_completed": epoch + 1, "best_original_val_mse": best,
            "validation_plateau": stale >= args.patience,
            "test_split_used": False, "best_sha256": sha256(output / "best.pt"),
            "latest_sha256": sha256(output / "latest.pt"),
        })


if __name__ == "__main__":
    main()
