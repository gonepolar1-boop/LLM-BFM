"""Causal, stateful behavior cloning of the frozen I-BFM action interface."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from student.dataset import StudentSequenceDataset
from student.model import StudentActor, StudentConfig


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def to_device(batch, device):
    return {
        name: to_device(value, device) if isinstance(value, dict)
        else value.to(device) if torch.is_tensor(value) else value
        for name, value in batch.items()
    }


def amp_context(device, enabled):
    return torch.autocast("cuda", dtype=torch.bfloat16) if enabled and device.type == "cuda" else nullcontext()


def closed_loop_selection_score(metrics):
    score = {
        "task_macro_final_success": float(metrics["task_macro_final_success"]),
        "task_macro_fall_rate": float(metrics["task_macro_fall_rate"]),
        "task_macro_normalized_goal_distance": float(metrics["task_macro_normalized_goal_distance"]),
    }
    if not np.isfinite(list(score.values())).all():
        raise ValueError(f"Closed-loop validation returned a non-finite selection score: {score}")
    return score


def closed_loop_score_key(score):
    return (
        round(score["task_macro_final_success"], 12),
        -round(score["task_macro_fall_rate"], 12),
        -score["task_macro_normalized_goal_distance"],
    )


def atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def batch_z(batch, shuffle):
    z = batch["z"]
    if shuffle:
        # Deliberately break the state/latent association, for a diagnostic only.
        flat = z.reshape(-1, z.shape[-1])
        valid = batch["valid_mask"].reshape(-1)
        selected = flat[valid]
        shuffled = flat.clone()
        shuffled[valid] = selected[torch.randperm(len(selected), device=z.device)]
        z = shuffled.reshape_as(z)
    return z


def run_epoch(model, dataset, args, device, optimizer=None, epoch=0):
    training = optimizer is not None
    model.train(training)
    hidden = None
    counts, squared, absolute = {}, {}, {}
    frames, start = 0, time.perf_counter()
    iterator = dataset.iter_tbptt_batches(
        args.batch_size, args.chunk_length,
        shuffle_episodes=training, seed=args.seed + epoch,
    )
    for batch in iterator:
        batch = to_device(batch, device)
        mask = batch["valid_mask"]
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), amp_context(device, args.amp):
            prediction, hidden = model(
                batch["observation"], batch_z(batch, args.shuffle_z and training), batch["command"],
                hidden=hidden, reset_mask=batch["reset_mask"], valid_mask=mask, return_hidden=True,
            )
            residual = prediction.float() - batch["raw_action"].float()
            loss = residual[mask].square().mean()
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad], args.gradient_clip,
            )
            optimizer.step()
        hidden = hidden.detach()
        values = residual.detach()
        n = int(mask.sum())
        frames += n
        for slot, task in enumerate(batch["tasks"]):
            valid = mask[slot]
            if not bool(valid.any()):
                continue
            error = values[slot][valid]
            counts[task] = counts.get(task, 0) + len(error)
            squared[task] = squared.get(task, torch.zeros(29, device=device)) + error.square().sum(0)
            absolute[task] = absolute.get(task, torch.zeros(29, device=device)) + error.abs().sum(0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    total = sum(counts.values())
    metrics = {
        "frames": frames, "seconds": time.perf_counter() - start,
        "mse": float(sum(value.sum() for value in squared.values()) / (total * 29)),
        "joint_mae": (sum(absolute.values()) / total).cpu().tolist(),
        "tasks": {
            task: {"frames": count, "mse": float(squared[task].mean() / count),
                   "joint_mae": (absolute[task] / count).cpu().tolist()}
            for task, count in counts.items()
        },
    }
    metrics["frames_per_second"] = frames / metrics["seconds"]
    metrics["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
    return metrics


def provenance(args, model):
    repo = Path(__file__).resolve().parents[2]
    git = lambda *command: subprocess.check_output(["git", *command], cwd=repo, text=True).strip()
    diff = git("diff", "HEAD", "--", "ibfm/student")
    if diff:
        (Path(args.output_dir) / "source.diff").write_text(diff + "\n")
    split_paths = [Path(args.split_dir) / name for name in ("split.json", "train.txt", "val.txt", "test.txt")]
    command_source = (
        "episode_goal_from_reset_pose" if args.episode_goal_command else
        "external_command_json" if args.command_json else
        "task_onehot_zero_displacement" if args.use_command else "disabled"
    )
    return {
        "arguments": {**vars(args), "latent_source": "oracle", "label_root": None},
        "model_config": dataclasses.asdict(model.config),
        "git_sha": git("rev-parse", "HEAD"), "git_dirty": git("status", "--short"),
        "source_sha256": {path.name: sha256(path) for path in Path(__file__).parent.glob("*.py")},
        "amp_precision": "bfloat16" if args.amp else "float32", "recurrent_precision": "float32",
        "split_sha256": {path.name: sha256(path) for path in split_paths},
        "dataset_sha256": {path.relative_to(args.dataset_root).as_posix(): sha256(path)
                           for path in sorted(Path(args.dataset_root).glob("*/*.h5"))},
        "teacher_sha256": sha256(Path(args.teacher_checkpoint) / "model/model.safetensors"),
        "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda,
        "hostname": platform.node(), "python_version": platform.python_version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(args.device) if torch.device(args.device).type == "cuda" else None,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "inheritance_report": model.inheritance_report,
        "latent_source": "oracle",
        "label_manifest_sha256": None,
        "command_sha256": sha256(args.command_json) if args.command_json else None,
        "closed_loop_scenarios_sha256": sha256(args.closed_loop_scenarios),
        "command_source": command_source,
        "goal_command_assumption": (
            "HDF5 frame-zero goal plus known reset pose are formatted once as an upstream simulator command; "
            "deployment must supply the same reset-frame displacement. This is not a live pose estimator or real-robot validation."
            if args.episode_goal_command else None
        ),
        "privilege_boundary": "student receives depth/state/last_action/history_actor, canonical z, external command only",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--closed-loop-scenarios", required=True,
                        help="Scenario JSON containing the independent closed-loop val and test cases")
    parser.add_argument("--resume")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=5,
                        help="Early-stop after this many closed-loop validation checks without improvement")
    parser.add_argument("--validation-interval", type=int, default=10,
                        help="Run closed-loop validation every this many training epochs")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=4728)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--no-z", action="store_true")
    parser.add_argument("--shuffle-z", action="store_true")
    parser.add_argument("--use-command", action="store_true")
    parser.add_argument("--command-json", help="External task -> instruction displacement [x,y,z]; never inferred from object/root GT")
    parser.add_argument("--episode-goal-command", action="store_true",
                        help="Compile task + frame-zero world goal in the known reset heading frame once per episode")
    parser.add_argument("--unfreeze-backbone", action="store_true")
    parser.add_argument("--unfreeze-last-blocks", type=int, default=0)
    args = parser.parse_args()
    if args.episode_goal_command and args.command_json:
        parser.error("--episode-goal-command and --command-json are mutually exclusive command sources")
    if args.episode_goal_command:
        args.use_command = True
    if args.validation_interval <= 0:
        parser.error("--validation-interval must be positive")
    if args.patience <= 0:
        parser.error("--patience must be positive")
    if not Path(args.closed_loop_scenarios).is_file():
        parser.error(f"Closed-loop scenario JSON does not exist: {args.closed_loop_scenarios}")
    # Delayed import avoids the evaluate.py -> run_epoch dependency at module import time.
    from student.evaluate import evaluate_closed_loop

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "latest.pt").exists() and not args.resume:
        parser.error("Use a new run directory or resume its checkpoint")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    config = StudentConfig(
        init_from_teacher=not args.from_scratch, freeze_backbone=not (args.unfreeze_backbone or args.from_scratch),
        use_depth=not args.no_depth, use_memory=not args.no_memory,
        use_z=not args.no_z, use_command=args.use_command,
        unfreeze_last_policy_blocks=args.unfreeze_last_blocks,
    )
    model = StudentActor.from_teacher_checkpoint(args.teacher_checkpoint, config, task="carry").to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5, min_lr=1e-6)
    commands = json.loads(Path(args.command_json).read_text()) if args.command_json else (
        {task: [0, 0, 0] for task in ("push_box", "carry_box", "kick_box")}
        if args.use_command and not args.episode_goal_command else None
    )
    train = StudentSequenceDataset(
        args.dataset_root, args.split_dir, "train",
        commands_by_task=commands, episode_goal_commands=args.episode_goal_command,
    )
    record = provenance(args, model)
    start_epoch, best_score, best_epoch = 0, None, None
    validation_checks, checks_without_improvement = 0, 0
    best_validation_metrics, last_validation_metrics = None, None
    if args.resume:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        for key in ("model_config", "split_sha256", "dataset_sha256", "teacher_sha256", "latent_source",
                    "label_manifest_sha256", "command_sha256", "closed_loop_scenarios_sha256"):
            if saved["provenance"][key] != record[key]:
                raise ValueError(f"Resume {key} differs from the recorded run")
        previous_args = saved["provenance"]["arguments"]
        previous_source = saved["provenance"].get("command_source", (
            "external_command_json" if previous_args.get("command_json") else
            "task_onehot_zero_displacement" if previous_args.get("use_command") else "disabled"
        ))
        if previous_source != record["command_source"]:
            raise ValueError("Resume command source differs from the recorded run")
        model.load_state_dict(saved["model"])
        model.inheritance_report = dict(saved["provenance"]["inheritance_report"])
        record["inheritance_report"] = model.inheritance_report
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch = saved["epoch"] + 1
        best_score = saved.get("best_score")
        best_epoch = saved.get("best_epoch")
        validation_checks = saved.get("validation_checks", 0)
        checks_without_improvement = saved.get("checks_without_improvement", 0)
        best_validation_metrics = saved.get("best_validation_metrics")
        last_validation_metrics = saved.get("last_validation_metrics")
        random.setstate(saved["random_state"])
        np.random.set_state(saved["numpy_state"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
        record["resume_from"] = {
            "path": args.resume, "sha256": sha256(args.resume), "epoch": start_epoch,
            "git_sha": saved["provenance"]["git_sha"],
            "source_sha256": saved["provenance"].get("source_sha256"),
        }
        with (output / "resumes.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
    else:
        write_json(output / "run.json", record)
    if start_epoch >= args.epochs:
        print(f"Checkpoint already reached {start_epoch} epochs; increase --epochs to continue.", flush=True)
        return
    stopped_early = False
    for epoch in range(start_epoch, args.epochs):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        training = run_epoch(model, train, args, device, optimizer, epoch)
        scheduler.step(training["mse"])
        epoch_number = epoch + 1
        run_validation = (
            epoch_number % args.validation_interval == 0 or epoch_number == args.epochs
        )
        validation_summary = None
        improved = False

        def make_checkpoint():
            return {
                **model.checkpoint_state(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "epoch": epoch, "best_score": best_score, "best_epoch": best_epoch,
                "validation_checks": validation_checks,
                "checks_without_improvement": checks_without_improvement,
                "best_validation_metrics": best_validation_metrics,
                "last_validation_metrics": last_validation_metrics,
                "provenance": record,
                "random_state": random.getstate(), "numpy_state": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            }

        if run_validation:
            candidate_path = output / "validation_candidate.pt"
            candidate = make_checkpoint()
            atomic_torch_save(candidate, candidate_path)
            validation_output = output / "closed_loop_val" / f"epoch_{epoch_number:04d}"
            evaluation = evaluate_closed_loop(
                candidate_path, args.closed_loop_scenarios, "val", validation_output,
                device=device, teacher_checkpoint=args.teacher_checkpoint, workers=3,
            )
            score = closed_loop_selection_score(evaluation)
            validation_checks += 1
            improved = best_score is None or closed_loop_score_key(score) > closed_loop_score_key(best_score)
            if improved:
                best_score, best_epoch = score, epoch_number
                checks_without_improvement = 0
            else:
                checks_without_improvement += 1

            validation_summary = {
                "split": "val",
                "selection_score": score,
                "improved": improved,
                "per_task": evaluation.get("per_task"),
                "rollout_count": len(evaluation.get("rollouts", [])),
                "output_dir": str(validation_output),
            }
            last_validation_metrics = validation_summary
            if improved:
                best_validation_metrics = validation_summary

            # Keep validation randomness out of the resumed training RNG stream.
            random.setstate(candidate["random_state"])
            np.random.set_state(candidate["numpy_state"])
            torch.set_rng_state(candidate["torch_rng"].cpu())
            if device.type == "cuda":
                torch.cuda.set_rng_state_all([state.cpu() for state in candidate["cuda_rng"]])

            candidate = make_checkpoint()
            atomic_torch_save(candidate, candidate_path)
            if improved:
                atomic_torch_save(candidate, output / "best.pt")

        item = {
            "epoch": epoch_number,
            "train": training,
            "closed_loop_validation": validation_summary,
            "lr": optimizer.param_groups[0]["lr"],
            "best_score": best_score,
            "best_epoch": best_epoch,
            "checks_without_improvement": checks_without_improvement,
        }
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item) + "\n")
        atomic_torch_save(make_checkpoint(), output / "latest.pt")
        print(json.dumps({
            "epoch": epoch_number, "train_mse": training["mse"],
            "lr": item["lr"], "frames_per_second": training["frames_per_second"],
            "peak_gpu_gb": training["peak_gpu_memory_bytes"] / 1e9,
            "closed_loop_validation": validation_summary,
            "best_score": best_score,
        }), flush=True)
        if run_validation and epoch_number >= args.min_epochs and checks_without_improvement >= args.patience:
            print("Closed-loop validation plateau: early stopping; test scenarios were not evaluated.", flush=True)
            stopped_early = True
            break
    write_json(output / "completion.json", {
        "epochs_completed": epoch + 1, "best_score": best_score, "best_epoch": best_epoch,
        "validation_checks": validation_checks,
        "checks_without_improvement": checks_without_improvement,
        "validation_plateau": stopped_early,
        "budget_exhausted": epoch + 1 == args.epochs and not stopped_early,
        "best_sha256": sha256(output / "best.pt") if (output / "best.pt").exists() else None,
        "latest_sha256": sha256(output / "latest.pt"),
    })


if __name__ == "__main__":
    main()
