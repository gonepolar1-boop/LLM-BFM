"""Supervised, causal object-state estimation from recorded D435i and proprioception.

Run with python -m humanoidverse.train_state_estimator. This entrypoint never
constructs a simulator, loads an I-BFM policy, or evaluates the held-out test set.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._pytree import tree_map
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from humanoidverse.agents.buffers.object_state_dataset import ObjectStateDataset
from humanoidverse.agents.misc.loggers import CSVLogger
from humanoidverse.agents.state_estimator.model import ObjectStateEstimatorConfig, rotation_6d_to_matrix
from humanoidverse.agents.utils import set_seed_everywhere

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS = ("push_box", "carry_box", "kick_box")
LOSS_WEIGHTS = {
    "position": 1.0,
    "rotation": 1.0,
    "linear_vel": 0.5,
    "angular_vel": 0.2,
    "contact": 0.5,
    "visibility": 0.2,
}
OCCLUSION_EDGES = (0.0, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, math.inf)


def rotation_error(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """SO(3) geodesic radians, using the official +X tangent / +Z normal axes."""
    predicted_rotation = rotation_6d_to_matrix(prediction.float())
    target_rotation = rotation_6d_to_matrix(target.float())
    relative = predicted_rotation.transpose(-1, -2) @ target_rotation
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    skew = torch.stack(
        (
            relative[..., 2, 1] - relative[..., 1, 2],
            relative[..., 0, 2] - relative[..., 2, 0],
            relative[..., 1, 0] - relative[..., 0, 1],
        ),
        dim=-1,
    ) * 0.5
    # atan2 avoids the infinite acos derivative at matching rotations.
    sine = torch.linalg.vector_norm(skew, dim=-1)
    return torch.atan2(sine, cosine)


def supervised_loss(prediction, target, mask, standard_deviation):
    """Regress every valid frame, including frames where the box is invisible."""
    losses = {}
    for name in ("position", "linear_vel", "angular_vel"):
        residual = (prediction[name][mask].float() - target[name][mask].float()) / standard_deviation[name]
        losses[name] = F.smooth_l1_loss(residual, torch.zeros_like(residual))
    losses["rotation"] = rotation_error(prediction["rotation"][mask], target["rotation"][mask]).square().mean()
    for name in ("contact", "visibility"):
        losses[name] = F.binary_cross_entropy_with_logits(prediction[name][mask].float(), target[name][mask].float())
    losses["total"] = sum(LOSS_WEIGHTS[name] * losses[name] for name in LOSS_WEIGHTS)
    return losses


def _binary_metrics(tp: float, fp: float, fn: float) -> dict[str, float | None]:
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2.0 * tp / (2.0 * tp + fp + fn) if 2.0 * tp + fp + fn else None,
    }


class EstimationMetrics:
    """Frame-weighted physical errors and binary counts; no model inputs here."""

    def __init__(self, device: torch.device):
        self.groups = {
            (task, visibility): torch.zeros(21, dtype=torch.float64, device=device)
            for task in ("overall", *TASKS)
            for visibility in ("all", "visible", "invisible")
        }
        self.occlusion = {
            (task, index): torch.zeros(3, dtype=torch.float64, device=device)
            for task in ("overall", *TASKS)
            for index in range(len(OCCLUSION_EDGES) - 1)
        }

    @torch.no_grad()
    def update(self, prediction, target, mask, tasks, invisible_age):
        predicted = {key: value.detach()[mask].float() for key, value in prediction.items()}
        truth = {key: value[mask].float() for key, value in target.items()}
        count = int(mask.sum())
        if not count:
            return
        position = predicted["position"] - truth["position"]
        linear = predicted["linear_vel"] - truth["linear_vel"]
        angular = predicted["angular_vel"] - truth["angular_vel"]
        visible = truth["visibility"].squeeze(-1) > 0.5
        age = invisible_age[mask].float()
        values = [
            torch.ones_like(age),
            position.abs().sum(-1),
            position.square().sum(-1),
            linear.abs().sum(-1),
            linear.square().sum(-1),
            angular.abs().sum(-1),
            angular.square().sum(-1),
            torch.rad2deg(rotation_error(predicted["rotation"], truth["rotation"])),
            torch.linalg.vector_norm(position, dim=-1),
        ]
        contact_prediction = predicted["contact"] >= 0.0
        contact_truth = truth["contact"] > 0.5
        binary_pairs = [
            (contact_prediction[:, 0], contact_truth[:, 0]),
            (contact_prediction[:, 1], contact_truth[:, 1]),
            (contact_prediction.all(-1), contact_truth.all(-1)),
            (predicted["visibility"].squeeze(-1) >= 0.0, visible),
        ]
        for positive, actual in binary_pairs:
            values.extend(((positive & actual).float(), (positive & ~actual).float(), (~positive & actual).float()))
        per_frame = torch.stack(values, dim=-1).double()
        for task in ("overall", *TASKS):
            if task == "overall":
                task_mask = torch.ones(count, dtype=torch.bool, device=mask.device)
            else:
                lanes = torch.tensor([value == task for value in tasks], dtype=torch.bool, device=mask.device)
                task_mask = lanes[:, None].expand_as(mask)[mask]
            for label, selection in (
                ("all", task_mask),
                ("visible", task_mask & visible),
                ("invisible", task_mask & ~visible),
            ):
                self.groups[(task, label)] += per_frame[selection].sum(0)
            for index, (low, high) in enumerate(zip(OCCLUSION_EDGES[:-1], OCCLUSION_EDGES[1:])):
                selection = task_mask & ~visible & (age >= low) & (age < high)
                self.occlusion[(task, index)] += per_frame[selection, :3].sum(0)

    def compute(self) -> dict[str, float | int | None]:
        result = {}
        for (task, visibility), values in self.groups.items():
            row = values.cpu().tolist()
            n = int(row[0])
            prefix = f"{task}/{visibility}"
            result[f"{prefix}/frames"] = n
            for name, offset, unit in (
                ("position", 1, "m"),
                ("linear_velocity", 3, "m_s"),
                ("angular_velocity", 5, "rad_s"),
            ):
                result[f"{prefix}/{name}_mae_{unit}"] = row[offset] / (3 * n) if n else None
                result[f"{prefix}/{name}_rmse_{unit}"] = math.sqrt(row[offset + 1] / (3 * n)) if n else None
            result[f"{prefix}/rotation_geodesic_deg"] = row[7] / n if n else None
            result[f"{prefix}/position_l2_mean_m"] = row[8] / n if n else None
            for index, name in enumerate(("contact_left", "contact_right", "contact_bilateral", "visibility")):
                counts = row[9 + 3 * index:12 + 3 * index]
                for metric, value in _binary_metrics(*counts).items():
                    result[f"{prefix}/{name}_{metric}"] = value
            # Micro counts combine the left and right labels; bilateral is a separate AND event.
            for metric, value in _binary_metrics(row[9] + row[12], row[10] + row[13], row[11] + row[14]).items():
                result[f"{prefix}/contact_micro_{metric}"] = value
        for (task, index), values in self.occlusion.items():
            n, absolute, squared = values.cpu().tolist()
            low, high = OCCLUSION_EDGES[index:index + 2]
            prefix = f"{task}/invisible_age_{low:g}_{high:g}s"
            result[f"{prefix}/frames"] = int(n)
            result[f"{prefix}/position_mae_m"] = absolute / (3 * n) if n else None
            result[f"{prefix}/position_rmse_m"] = math.sqrt(squared / (3 * n)) if n else None
        return result


def validate(model, dataset, device, standard_deviation, *, batch_size, chunk_length, amp):
    """Causal full-episode validation with persistent state, not independent windows."""
    model.eval()
    hidden = None
    loss_sums = torch.zeros(len(LOSS_WEIGHTS) + 1, dtype=torch.float64, device=device)
    names = (*LOSS_WEIGHTS, "total")
    frames = 0
    metrics = EstimationMetrics(device)
    with torch.no_grad():
        for cpu_batch in dataset.iter_batches("val", batch_size=batch_size, chunk_length=chunk_length, shuffle=False):
            batch = dict(cpu_batch)
            for key in ("depth", "proprio", "targets", "mask", "reset", "invisible_age"):
                batch[key] = tree_map(lambda tensor: tensor.to(device), batch[key])
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                prediction, hidden = model(
                    batch["depth"], batch["proprio"], hidden, lengths=batch["lengths"], reset=batch["reset"]
                )
            # Only an actual episode/physical-intervention boundary resets a lane.
            hidden = hidden.detach()
            losses = supervised_loss(prediction, batch["targets"], batch["mask"], standard_deviation)
            count = int(batch["mask"].sum())
            loss_sums += torch.stack([losses[name].detach().double() for name in names]) * count
            frames += count
            metrics.update(prediction, batch["targets"], batch["mask"], batch["tasks"], batch["invisible_age"])
    if not frames:
        raise ValueError("The validation split has no usable frames.")
    report = metrics.compute()
    report.update({f"loss/{name}": float(value) / frames for name, value in zip(names, loss_sums.cpu().tolist())})
    return report


def _write_checkpoint(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _convergence(history, window, tolerance):
    if len(history) < 2 * window:
        return False
    for name in ("train", "validation", "position", "rotation"):
        older = torch.tensor([row[name] for row in history[-2 * window:-window]], dtype=torch.float64)
        recent = torch.tensor([row[name] for row in history[-window:]], dtype=torch.float64)
        scale = max(abs(float(older.mean())), 1e-8)
        if abs(float(recent.mean() - older.mean())) / scale > tolerance:
            return False
        if float(recent.std(unbiased=False)) / max(abs(float(recent.mean())), 1e-8) > 0.05:
            return False
    return True


def train(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
    set_seed_everywhere(args.seed)
    dataset_root = args.dataset_root if args.dataset_root.is_absolute() else REPO_ROOT / args.dataset_root
    split_dir = args.split_dir if args.split_dir.is_absolute() else REPO_ROOT / args.split_dir
    work_dir = args.work_dir if args.work_dir.is_absolute() else REPO_ROOT / args.work_dir
    work_dir = work_dir.resolve()
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(work_dir / "checkpoint" / "latest.pt", map_location="cpu", weights_only=False)
        fixed_fields = ("batch_size", "chunk_length", "lr", "weight_decay", "gradient_clip", "seed", "amp")
        previous_train = checkpoint["config"]["train"]
        changed = [name for name in fixed_fields if getattr(args, name) != previous_train[name]]
        for name in ("scheduler", "scheduler_patience", "min_lr", "ema_decay"):
            if name in previous_train and getattr(args, name) != previous_train[name]:
                changed.append(name)
        if changed:
            raise ValueError(f"Resume changes training settings: {', '.join(changed)}")
    elif work_dir.exists() and any(work_dir.iterdir()):
        raise FileExistsError(f"Training output is not empty: {work_dir}; choose a new --work-dir.")
    features = checkpoint["config"].get("features", {}) if checkpoint is not None else {}
    dataset = ObjectStateDataset(
        dataset_root.resolve(), split_dir.resolve(),
        depth_validity=features.get("depth_validity", args.depth_validity),
        fk_features=features.get("fk_features", args.fk_features),
        robot_config=features.get("robot_config", args.robot_config),
    )
    if checkpoint is not None and dataset.split_info != checkpoint["split"]:
        raise ValueError("Resume requires the checkpoint's episode split.")
    if checkpoint is not None and "features" in checkpoint["config"] and dataset.feature_config != checkpoint["config"]["features"]:
        raise ValueError("Resume feature definitions or robot XML differ from the checkpoint.")
    normalization = checkpoint["normalization"] if checkpoint is not None else dataset.normalization_statistics()
    model_cfg = ObjectStateEstimatorConfig(**checkpoint["config"]["model"]) if checkpoint is not None else ObjectStateEstimatorConfig(
        hidden_dim=args.hidden_dim, depth_encoder_type=args.depth_encoder_type, fusion_type=args.fusion_type,
        depth_channels=dataset.depth_channels, proprio_dim=dataset.proprio_dim,
    )
    model = model_cfg.build(normalization=normalization).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if checkpoint is not None:
        model.load_state_dict(checkpoint.get("train_model", checkpoint["model"]))
        optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler = None
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=args.scheduler_patience, threshold=0.01, min_lr=args.min_lr
        )
        if checkpoint is not None and checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay)) if args.ema_decay else None
    if ema is not None:
        if checkpoint is not None and checkpoint.get("ema") is not None:
            ema.load_state_dict(checkpoint["ema"])
        ema.module.gru.flatten_parameters()
    standard_deviation = {
        name: torch.tensor(normalization[name]["std"], dtype=torch.float32, device=device)
        for name in ("position", "linear_vel", "angular_vel")
    }
    model_config = model.cfg.model_dump(mode="json")
    config = {
        "train": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "model": model_config,
        "features": dataset.feature_config,
        "camera": dataset.camera_config,
        "loss_weights": LOSS_WEIGHTS,
        "regression_loss": "SmoothL1(beta=1.0) on train-standardized position and velocity residuals",
        "selection_metric": "validation/loss/total; lower is better",
        "regression_metrics": "Coordinate-averaged MAE/RMSE in physical units; position L2 mean is reported separately.",
        "binary_metrics": "Logit threshold 0; undefined precision/recall/F1 is null. Bilateral means both hands simultaneously.",
        "occlusion_metric": "Position error grouped by causal elapsed invisible age in seconds; no future run duration is used.",
        "occlusion_edges_s": [value if math.isfinite(value) else "inf" for value in OCCLUSION_EDGES],
        "history_boundaries": "Reset at episode and physical pose interventions; goal-only changes retain state. No event features.",
        "amp": "BF16 encoders/heads, FP32 recurrent state and SO(3) operations" if args.amp else "FP32",
        "test_usage": "Manifest retained for provenance; test episodes are not evaluated or used for selection.",
    }
    if checkpoint is not None:
        for key in ("camera", "loss_weights", "regression_loss", "selection_metric"):
            if config[key] != checkpoint["config"][key]:
                raise ValueError(f"Resume changes {key}.")
    work_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = work_dir / "checkpoint"
    checkpoint_dir.mkdir(exist_ok=True)
    if checkpoint is None:
        for name, value in (("config.json", config), ("normalization.json", normalization), ("split.json", dataset.split_info)):
            (work_dir / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    training_logger = CSVLogger(work_dir / "train.csv")
    validation_logger = CSVLogger(work_dir / "validation.csv")
    best_loss, bad_epochs, global_step, start_epoch = math.inf, 0, 0, 1
    convergence_history = []
    converged = False
    if checkpoint is not None:
        best_loss = checkpoint["best_validation_loss"]
        bad_epochs = checkpoint["epochs_without_improvement"]
        global_step = checkpoint["step"]
        start_epoch = checkpoint["epoch"] + 1
        convergence_history = checkpoint.get("convergence_history", [])
        if "rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["rng_state"])
            if device.type == "cuda" and checkpoint["cuda_rng_state"] is not None:
                torch.cuda.set_rng_state(checkpoint["cuda_rng_state"], device)
    print(
        f"[state-estimator] device={device} amp={args.amp} output={work_dir} "
        f"start_epoch={start_epoch} step={global_step} best={best_loss:.6f} patience={bad_epochs}/{args.patience}",
        flush=True,
    )
    last_epoch = start_epoch - 1
    stop_reason = "epoch_limit"
    # Checkpoints are written after complete epochs; their recurrent lanes have ended.
    for epoch in range(start_epoch, args.epochs + 1):
        last_epoch = epoch
        model.train()
        hidden = None
        sums = torch.zeros(len(LOSS_WEIGHTS) + 1, dtype=torch.float64, device=device)
        names = (*LOSS_WEIGHTS, "total")
        frames, epoch_step = 0, 0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        batches = dataset.iter_batches(
            "train", batch_size=args.batch_size, chunk_length=args.chunk_length, shuffle=True, seed=args.seed + epoch - 1
        )
        for cpu_batch in batches:
            batch = dict(cpu_batch)
            for key in ("depth", "proprio", "targets", "mask", "reset", "invisible_age"):
                batch[key] = tree_map(lambda tensor: tensor.to(device), batch[key])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
                prediction, hidden = model(
                    batch["depth"], batch["proprio"], hidden, lengths=batch["lengths"], reset=batch["reset"]
                )
            losses = supervised_loss(prediction, batch["targets"], batch["mask"], standard_deviation)
            if not bool(torch.isfinite(losses["total"])):
                raise FloatingPointError(f"Nonfinite training loss at epoch={epoch} step={global_step}.")
            losses["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            if ema is not None:
                ema.update_parameters(model)
            # Truncated BPTT: carry the numerical state, not the previous chunk's graph.
            hidden = hidden.detach()
            count = int(batch["mask"].sum())
            sums += torch.stack([losses[name].detach().double() for name in names]) * count
            frames += count
            global_step += 1
            epoch_step += 1
            if epoch_step % args.log_every == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - started
                average = sums.cpu().tolist()
                row = {
                    "epoch": epoch, "step": global_step, "frames": frames,
                    "lr": optimizer.param_groups[0]["lr"], "frames_per_second": frames / elapsed,
                    "memory_allocated_mib": torch.cuda.memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0,
                    "memory_peak_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0,
                    **{f"loss/{name}": float(value) / frames for name, value in zip(names, average)},
                }
                training_logger.log(row)
                print(
                    f"[train] epoch={epoch} step={global_step} loss={row['loss/total']:.6f} lr={row['lr']:.2e} "
                    f"frames/s={row['frames_per_second']:.1f} GPU={row['memory_allocated_mib']:.1f}MiB "
                    f"peak={row['memory_peak_mib']:.1f}MiB", flush=True
                )
        if not frames:
            raise ValueError("The training split has no usable frames.")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - started
        # Log every epoch even when fewer than log_every chunks were available.
        train_row = {
            "epoch": epoch, "step": global_step, "frames": frames,
            "lr": optimizer.param_groups[0]["lr"], "frames_per_second": frames / train_seconds,
            "memory_allocated_mib": torch.cuda.memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0,
            "memory_peak_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0,
            **{f"loss/{name}": float(value) / frames for name, value in zip(names, sums.cpu().tolist())},
        }
        if epoch_step % args.log_every:
            training_logger.log(train_row)
        evaluation_model = ema.module if ema is not None else model
        validation = validate(
            evaluation_model, dataset, device, standard_deviation, batch_size=args.batch_size,
            chunk_length=args.chunk_length, amp=args.amp
        )
        validation_logger.log({"epoch": epoch, "step": global_step, **validation})
        score = validation["loss/total"]
        if not math.isfinite(score):
            raise FloatingPointError(f"Nonfinite validation score at epoch={epoch}.")
        improved = score < best_loss
        if improved:
            best_loss, bad_epochs = score, 0
        else:
            bad_epochs += 1
        if scheduler is not None:
            scheduler.step(score)
        convergence_history.append({
            "train": train_row["loss/total"], "validation": score,
            "position": validation["overall/all/position_rmse_m"],
            "rotation": validation["overall/all/rotation_geodesic_deg"],
        })
        converged = bool(
            args.convergence_window and epoch >= args.min_epochs and bad_epochs >= args.patience
            and _convergence(convergence_history, args.convergence_window, args.convergence_tolerance)
        )
        payload = {
            "schema_version": 1, "epoch": epoch, "step": global_step,
            "model": evaluation_model.state_dict(), "train_model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "ema": ema.state_dict() if ema is not None else None,
            "convergence_history": convergence_history, "converged": converged,
            "config": config, "normalization": normalization, "split": dataset.split_info,
            "validation": validation, "best_validation_loss": best_loss,
            "epochs_without_improvement": bad_epochs,
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        _write_checkpoint(checkpoint_dir / "latest.pt", payload)
        if improved:
            _write_checkpoint(checkpoint_dir / "best.pt", payload)
        position_rmse = validation["overall/all/position_rmse_m"]
        rotation_deg = validation["overall/all/rotation_geodesic_deg"]
        print(
            f"[epoch] {epoch}/{args.epochs} train_loss={train_row['loss/total']:.6f} val_loss={score:.6f} "
            f"position_RMSE={position_rmse:.5f}m rotation={rotation_deg:.3f}deg "
            f"lr={train_row['lr']:.2e} frames/s={train_row['frames_per_second']:.1f} "
            f"GPU_peak={train_row['memory_peak_mib']:.1f}MiB best={best_loss:.6f} patience={bad_epochs}/{args.patience}",
            flush=True,
        )
        if converged or (not args.convergence_window and epoch >= args.min_epochs and bad_epochs >= args.patience):
            stop_reason = "stable_convergence" if converged else "early_stopping"
            print(f"[state-estimator] {'stable convergence' if converged else 'early stopping'} after epoch {epoch}.", flush=True)
            break
    summary = {
        "last_epoch": last_epoch,
        "converged": converged,
        "stop_reason": stop_reason,
        "best_validation_loss": best_loss,
        "convergence_window": args.convergence_window,
        "convergence_tolerance": args.convergence_tolerance,
        "recent_relative_std_limit": 0.05,
    }
    (work_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Supervised stateful object-state estimation, with no policy or simulator.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/object_state_v3"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/object_state_g14"))
    parser.add_argument("--work-dir", type=Path, default=Path("runs/object_state_estimator"))
    parser.add_argument("--resume", action="store_true", help="Continue work-dir/checkpoint/latest.pt at the next epoch.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20, help="Total target epochs, including completed epochs.")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, choices=(128, 256), default=128)
    parser.add_argument("--depth-encoder-type", choices=("baseline", "residual"), default="baseline")
    parser.add_argument("--fusion-type", choices=("concat", "gated"), default="concat")
    parser.add_argument("--depth-validity", action="store_true")
    parser.add_argument("--fk-features", action="store_true")
    parser.add_argument("--robot-config", type=Path, default=Path("configs/robots/g1_29dof.yaml"))
    parser.add_argument("--scheduler", choices=("none", "plateau"), default="none")
    parser.add_argument("--scheduler-patience", type=int, default=8)
    parser.add_argument("--min-lr", type=float, default=3e-6)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--min-epochs", type=int, default=0)
    parser.add_argument("--convergence-window", type=int, default=0)
    parser.add_argument("--convergence-tolerance", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=4728)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
