"""Supervised, causal object-state estimation from recorded D435i and proprioception.

Run with python -m humanoidverse.train_state_estimator. This entrypoint never
constructs a simulator, loads an I-BFM policy, or evaluates the held-out test set.
"""
from __future__ import annotations

import argparse
import hashlib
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
from humanoidverse.agents.state_estimator.control import (
    compute_control_losses, frozen_policy_digest, geometry_measurement_losses, load_frozen_policy,
)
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
GEOMETRY_MEASUREMENT_WEIGHT = 0.01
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


def validate(model, dataset, device, standard_deviation, *, batch_size, chunk_length, amp, split="val"):
    """Causal full-episode validation; test is reachable only through evaluate-only."""
    model.eval()
    hidden = None
    loss_sums = torch.zeros(len(LOSS_WEIGHTS) + 1, dtype=torch.float64, device=device)
    names = (*LOSS_WEIGHTS, "total")
    measurement_names = ("position", "rotation", "visibility", "total")
    measurement_sums = torch.zeros(len(measurement_names), dtype=torch.float64, device=device)
    measure_geometry = bool(getattr(model.cfg, "geometry_measurement", False))
    frames = 0
    metrics = EstimationMetrics(device)
    with torch.no_grad():
        for cpu_batch in dataset.iter_batches(split, batch_size=batch_size, chunk_length=chunk_length, shuffle=False):
            batch = dict(cpu_batch)
            for key in ("depth", "proprio", "state", "last_action", "targets", "mask", "reset", "invisible_age"):
                batch[key] = tree_map(lambda tensor: tensor.to(device), batch[key])
            if "geometry" in batch:
                batch["geometry"] = batch["geometry"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                prediction, hidden = model(
                    batch["depth"], batch["proprio"], hidden,
                    lengths=batch["lengths"], reset=batch["reset"], geometry=batch.get("geometry"),
                )
            hidden = hidden.detach()
            losses = supervised_loss(prediction, batch["targets"], batch["mask"], standard_deviation)
            count = int(batch["mask"].sum())
            loss_sums += torch.stack([losses[name].detach().double() for name in names]) * count
            if measure_geometry:
                measurement = geometry_measurement_losses(
                    prediction, batch["targets"], batch["mask"], standard_deviation
                )
                measurement_sums += torch.stack([
                    measurement[name].detach().double() for name in measurement_names
                ]) * count
            frames += count
            metrics.update(prediction, batch["targets"], batch["mask"], batch["tasks"], batch["invisible_age"])
    if not frames:
        raise ValueError(f"The {split} split has no usable frames.")
    report = metrics.compute()
    report.update({f"loss/{name}": float(value) / frames for name, value in zip(names, loss_sums.cpu().tolist())})
    if measure_geometry:
        report.update({
            f"loss/measurement_{name}": float(value) / frames
            for name, value in zip(measurement_names, measurement_sums.cpu().tolist())
        })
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


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_validation_test_splits(dataset, source_checkpoint):
    current = dataset.split_info.get("paths", {})
    source = source_checkpoint.get("split", {}).get("paths", {})
    for split in ("val", "test"):
        if current.get(split) != source.get(split):
            raise ValueError(f"{split} episodes must remain fixed when initializing or evaluating a checkpoint.")


def _check_base_features(dataset, source_features):
    stable_keys = (
        "depth_validity", "fk_features", "proprio_dim", "robot_config", "xml_path",
        "xml_sha256", "joint_order", "default_joint_angles", "bodies", "fk_order",
    )
    for key in stable_keys:
        if key in source_features and dataset.feature_config.get(key) != source_features[key]:
            raise ValueError(f"Dataset feature {key!r} differs from the initialization checkpoint.")


def _selected_control_losses(policy, prediction, batch, standard_deviation, maximum_samples, *, verify_replay):
    control = batch.get("control")
    if control is None:
        return None
    valid = batch["mask"].bool() & control["control_valid"].bool()
    indices = torch.nonzero(valid, as_tuple=False)
    if indices.numel() == 0:
        return None
    if indices.shape[0] > maximum_samples:
        indices = indices.index_select(0, torch.randperm(indices.shape[0], device=indices.device)[:maximum_samples])
    rows, columns = indices.unbind(dim=1)
    def select_frame(value):
        if torch.is_tensor(value) and value.ndim >= 2 and tuple(value.shape[:2]) == tuple(valid.shape):
            return value[rows, columns]
        return value
    selected_prediction = {
        key: value[rows, columns]
        for key, value in prediction.items()
        if torch.is_tensor(value) and value.ndim >= 2 and tuple(value.shape[:2]) == tuple(valid.shape)
    }
    selected_control = tree_map(select_frame, control)
    selected_target = {key: value[rows, columns] for key, value in batch["targets"].items()}
    return compute_control_losses(
        policy, selected_prediction, batch["state"][rows, columns], batch["last_action"][rows, columns],
        selected_control, selected_target, standard_deviation, verify_replay=verify_replay,
    )


def evaluate_only(args):
    if args.initialize_from is None or args.evaluation_output is None:
        raise ValueError("--evaluate-only requires --initialize-from and --evaluation-output.")
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
    source_path = args.initialize_from if args.initialize_from.is_absolute() else REPO_ROOT / args.initialize_from
    source_path = source_path.resolve()
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    features = config.get("features", {})
    model_cfg = ObjectStateEstimatorConfig(**config["model"])
    dataset_root = args.dataset_root if args.dataset_root.is_absolute() else REPO_ROOT / args.dataset_root
    split_dir = args.split_dir if args.split_dir.is_absolute() else REPO_ROOT / args.split_dir
    dataset = ObjectStateDataset(
        dataset_root.resolve(), split_dir.resolve(),
        depth_validity=features.get("depth_validity", False), fk_features=features.get("fk_features", False),
        robot_config=features.get("robot_config", args.robot_config),
        geometry_measurement=model_cfg.geometry_measurement, control_supervision=False,
    )
    _check_validation_test_splits(dataset, checkpoint)
    _check_base_features(dataset, features)
    normalization = checkpoint["normalization"]
    model = model_cfg.build(normalization=normalization).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    standard_deviation = {
        name: torch.tensor(normalization[name]["std"], dtype=torch.float32, device=device)
        for name in ("position", "linear_vel", "angular_vel")
    }
    report = validate(
        model, dataset, device, standard_deviation, batch_size=args.batch_size,
        chunk_length=args.chunk_length, amp=args.amp, split=args.evaluation_split,
    )
    output = args.evaluation_output if args.evaluation_output.is_absolute() else REPO_ROOT / args.evaluation_output
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(source_path),
        "checkpoint_sha256": _sha256_file(source_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "split": args.evaluation_split,
        "metrics": report,
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(f"[state-estimator] evaluation-only split={args.evaluation_split} output={output}", flush=True)


def train(args):
    if args.evaluate_only:
        return evaluate_only(args)
    if args.resume and args.initialize_from is not None:
        raise ValueError("Use either --resume or --initialize-from, not both.")
    if args.control_loss_weight < 0 or args.control_geometry_weight < 0:
        raise ValueError("Control auxiliary weights must be non-negative.")
    if args.control_samples <= 0:
        raise ValueError("--control-samples must be positive.")

    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
    set_seed_everywhere(args.seed)
    dataset_root = args.dataset_root if args.dataset_root.is_absolute() else REPO_ROOT / args.dataset_root
    split_dir = args.split_dir if args.split_dir.is_absolute() else REPO_ROOT / args.split_dir
    work_dir = args.work_dir if args.work_dir.is_absolute() else REPO_ROOT / args.work_dir
    work_dir = work_dir.resolve()
    if not args.resume and work_dir.exists() and any(path.name != ".training.lock" for path in work_dir.iterdir()):
        raise FileExistsError(f"Training output is not empty: {work_dir}; choose a new --work-dir.")

    resume_checkpoint = None
    initialize_checkpoint = None
    initialize_path = None
    initialize_sha256 = None
    if args.resume:
        resume_checkpoint = torch.load(work_dir / "checkpoint" / "latest.pt", map_location="cpu", weights_only=False)
        previous_train = resume_checkpoint["config"]["train"]
        fixed_fields = (
            "batch_size", "chunk_length", "lr", "weight_decay", "gradient_clip", "seed", "amp",
            "control_loss_weight", "control_geometry_weight", "control_samples", "geometry_measurement",
            "extra_train_roots", "policy_checkpoint",
        )
        changed = []
        for name in fixed_fields:
            previous = previous_train.get(name, _jsonable(getattr(args, name)))
            if _jsonable(getattr(args, name)) != previous:
                changed.append(name)
        for name in ("scheduler", "scheduler_patience", "min_lr", "ema_decay"):
            if name in previous_train and _jsonable(getattr(args, name)) != previous_train[name]:
                changed.append(name)
        if changed:
            raise ValueError(f"Resume changes training settings: {', '.join(changed)}")
    elif args.initialize_from is not None:
        initialize_path = args.initialize_from if args.initialize_from.is_absolute() else REPO_ROOT / args.initialize_from
        initialize_path = initialize_path.resolve()
        initialize_checkpoint = torch.load(initialize_path, map_location="cpu", weights_only=False)
        initialize_sha256 = _sha256_file(initialize_path)

    source_checkpoint = resume_checkpoint or initialize_checkpoint
    source_config = source_checkpoint["config"] if source_checkpoint is not None else {}
    features = source_config.get("features", {})
    source_model_config = dict(source_config.get("model", {}))
    source_geometry = bool(source_model_config.get("geometry_measurement", False))
    if resume_checkpoint is not None:
        geometry_enabled = source_geometry
        args.geometry_measurement = geometry_enabled
    else:
        geometry_enabled = bool(args.geometry_measurement)
        if source_geometry and not geometry_enabled:
            raise ValueError("Initializing from a geometry-measurement checkpoint requires --geometry-measurement.")
    control_enabled = bool(args.control_loss_weight or args.control_geometry_weight)
    dataset = ObjectStateDataset(
        dataset_root.resolve(), split_dir.resolve(),
        depth_validity=features.get("depth_validity", args.depth_validity),
        fk_features=features.get("fk_features", args.fk_features),
        robot_config=features.get("robot_config", args.robot_config),
        extra_train_roots=args.extra_train_roots,
        geometry_measurement=geometry_enabled,
        control_supervision=control_enabled,
    )
    if resume_checkpoint is not None:
        if dataset.split_info != resume_checkpoint["split"]:
            raise ValueError("Resume requires the checkpoint's complete episode split, including extra train roots.")
        _check_base_features(dataset, features)
        if dataset.feature_config != features:
            raise ValueError("Resume feature definitions or robot XML differ from the checkpoint.")
    elif initialize_checkpoint is not None:
        _check_validation_test_splits(dataset, initialize_checkpoint)
        _check_base_features(dataset, features)

    normalization = source_checkpoint["normalization"] if source_checkpoint is not None else dataset.normalization_statistics()
    if source_checkpoint is not None:
        model_config = dict(source_model_config)
        model_config["geometry_measurement"] = geometry_enabled
        model_cfg = ObjectStateEstimatorConfig(**model_config)
    else:
        model_config = None
        model_cfg = ObjectStateEstimatorConfig(
            hidden_dim=args.hidden_dim, depth_encoder_type=args.depth_encoder_type,
            fusion_type=args.fusion_type, depth_channels=dataset.depth_channels,
            proprio_dim=dataset.proprio_dim, geometry_measurement=geometry_enabled,
        )
    model = model_cfg.build(normalization=normalization).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint.get("train_model", resume_checkpoint["model"]), strict=True)
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
    elif initialize_checkpoint is not None:
        source_state = initialize_checkpoint.get("model", initialize_checkpoint.get("train_model"))
        if source_geometry == geometry_enabled:
            model.load_state_dict(source_state, strict=True)
        else:
            # New geometry runs may miss only parameters added by that front-end.
            base_model_config = dict(model_config)
            base_model_config["geometry_measurement"] = False
            base_model = ObjectStateEstimatorConfig(**base_model_config).build(normalization=normalization)
            new_geometry_keys = set(model.state_dict()) - set(base_model.state_dict())
            incompatible = model.load_state_dict(source_state, strict=False)
            if set(incompatible.missing_keys) != new_geometry_keys or incompatible.unexpected_keys:
                raise RuntimeError(
                    "Geometry warm start may omit only new geometry keys; "
                    f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
                )
            del base_model

    scheduler = None
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=args.scheduler_patience, threshold=0.01, min_lr=args.min_lr
        )
        if resume_checkpoint is not None and resume_checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(resume_checkpoint["scheduler"])
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay)) if args.ema_decay else None
    if ema is not None:
        if resume_checkpoint is not None and resume_checkpoint.get("ema") is not None:
            ema.load_state_dict(resume_checkpoint["ema"])
        ema.module.gru.flatten_parameters()
    standard_deviation = {
        name: torch.tensor(normalization[name]["std"], dtype=torch.float32, device=device)
        for name in ("position", "linear_vel", "angular_vel")
    }

    policy = None
    policy_provenance = None
    policy_digest_start = None
    if control_enabled:
        policy_path = args.policy_checkpoint if args.policy_checkpoint.is_absolute() else REPO_ROOT / args.policy_checkpoint
        policy, policy_provenance = load_frozen_policy(policy_path, device)
        policy_digest_start = frozen_policy_digest(policy)
        policy_provenance["frozen_modules_sha256_initial"] = policy_digest_start

    model_config_dump = model.cfg.model_dump(mode="json")
    config = {
        "train": _jsonable(vars(args)),
        "model": model_config_dump,
        "features": dataset.feature_config,
        "camera": dataset.camera_config,
        "loss_weights": LOSS_WEIGHTS,
        "geometry_measurement_loss_weight": GEOMETRY_MEASUREMENT_WEIGHT,
        "geometry_measurement_loss": "visible-frame standardized position SmoothL1 + rotation geodesic squared; visibility BCE on all valid frames",
        "control_auxiliary": {
            "action_weight": args.control_loss_weight,
            "action_normalization": "none; pilot unmasked-32-frame SmoothL1 0.00489 at weight 0.1 gave position-gradient norm 0.00239",
            "geometry_weight": args.control_geometry_weight,
            "samples_per_chunk_max": args.control_samples,
            "geometry_scope": "valid frames where the actual policy object context is masked; position/rotation/goal/hand-box geometry",
            "contact_forward": "hard logit >= 0 with sigmoid straight-through gradient",
            "prompt": "saved canonical z; recompute official actor prompt for reference and estimated observations",
            "differentiable_normalizer": "frozen eval statistics through the saved normalizer module",
            "saved_policy_replay_tolerance": 5e-4,
            "frozen_policy": policy_provenance,
        },
        "initialization": None if initialize_checkpoint is None else {
            "path": str(initialize_path), "sha256": initialize_sha256,
            "epoch": initialize_checkpoint.get("epoch"),
            "source_model": initialize_checkpoint["config"].get("model", {}),
            "normalization_source": "initialize-from checkpoint",
        },
        "selection_metric": "validation/loss/total; lower is better",
        "regression_loss": "SmoothL1(beta=1.0) on train-standardized position and velocity residuals",
        "regression_metrics": "Coordinate-averaged MAE/RMSE in physical units; position L2 mean is reported separately.",
        "binary_metrics": "Logit threshold 0; undefined precision/recall/F1 is null. Bilateral means both hands simultaneously.",
        "occlusion_metric": "Position error grouped by causal elapsed invisible age in seconds; no future run duration is used.",
        "occlusion_edges_s": [value if math.isfinite(value) else "inf" for value in OCCLUSION_EDGES],
        "history_boundaries": "Reset at episode and physical pose interventions; goal-only changes retain state. No event features.",
        "amp": "BF16 encoders/heads, FP32 recurrent state and SO(3) operations" if args.amp else "FP32",
        "test_usage": "Test episodes are never evaluated during training; use --evaluate-only after training.",
    }
    if resume_checkpoint is not None:
        for key in ("camera", "loss_weights", "regression_loss", "selection_metric", "features"):
            if config[key] != resume_checkpoint["config"][key]:
                raise ValueError(f"Resume changes {key}.")
        for key in ("geometry_measurement_loss_weight", "control_auxiliary"):
            if config[key] != resume_checkpoint["config"].get(key):
                raise ValueError(f"Resume changes {key}.")

    work_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = work_dir / "checkpoint"
    checkpoint_dir.mkdir(exist_ok=True)
    if resume_checkpoint is None:
        for name, value in (("config.json", config), ("normalization.json", normalization), ("split.json", dataset.split_info)):
            (work_dir / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    training_logger = CSVLogger(work_dir / "train.csv")
    validation_logger = CSVLogger(work_dir / "validation.csv")
    best_loss, bad_epochs, global_step, start_epoch = math.inf, 0, 0, 1
    convergence_history, converged = [], False
    if resume_checkpoint is not None:
        best_loss = resume_checkpoint["best_validation_loss"]
        bad_epochs = resume_checkpoint["epochs_without_improvement"]
        global_step = resume_checkpoint["step"]
        start_epoch = resume_checkpoint["epoch"] + 1
        convergence_history = resume_checkpoint.get("convergence_history", [])
        if "rng_state" in resume_checkpoint:
            torch.set_rng_state(resume_checkpoint["rng_state"])
            if device.type == "cuda" and resume_checkpoint["cuda_rng_state"] is not None:
                torch.cuda.set_rng_state(resume_checkpoint["cuda_rng_state"], device)
    print(
        f"[state-estimator] device={device} amp={args.amp} output={work_dir} start_epoch={start_epoch} "
        f"step={global_step} best={best_loss:.6f} patience={bad_epochs}/{args.patience}", flush=True,
    )
    last_epoch, stop_reason = start_epoch - 1, "epoch_limit"
    measurement_names = ("position", "rotation", "visibility", "total")
    control_names = ("action", "geometry", "geometry_position", "geometry_rotation", "geometry_goal", "geometry_hand_box", "predicted_action_mae")
    replay_verified = False
    replay_stats = None

    for epoch in range(start_epoch, args.epochs + 1):
        last_epoch = epoch
        model.train()
        hidden = None
        sums = torch.zeros(len(LOSS_WEIGHTS) + 1, dtype=torch.float64, device=device)
        names = (*LOSS_WEIGHTS, "total")
        measurement_sums = torch.zeros(len(measurement_names), dtype=torch.float64, device=device)
        control_sums = torch.zeros(len(control_names), dtype=torch.float64, device=device)
        optimization_sum = torch.zeros((), dtype=torch.float64, device=device)
        control_count = torch.zeros((), dtype=torch.float64, device=device)
        masked_count = torch.zeros((), dtype=torch.float64, device=device)
        frames, epoch_step = 0, 0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()

        def make_train_row():
            average = sums.cpu().tolist()
            row = {
                "epoch": epoch, "step": global_step, "frames": frames,
                "lr": optimizer.param_groups[0]["lr"],
                "frames_per_second": frames / max(time.perf_counter() - started, 1e-8),
                "memory_allocated_mib": torch.cuda.memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0,
                "memory_peak_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0,
                **{f"loss/{name}": float(value) / max(frames, 1) for name, value in zip(names, average)},
                "loss/optimization_total": float(optimization_sum.cpu()) / max(frames, 1),
                "loss/measurement_position": 0.0, "loss/measurement_rotation": 0.0,
                "loss/measurement_visibility": 0.0, "loss/measurement_total": 0.0,
                "control/action": 0.0, "control/geometry": 0.0,
                "control/geometry_position": 0.0, "control/geometry_rotation": 0.0,
                "control/geometry_goal": 0.0, "control/geometry_hand_box": 0.0,
                "control/predicted_action_mae": 0.0, "control/sampled_frames": float(control_count.cpu()),
                "control/masked_frames": float(masked_count.cpu()),
                "control/replay_action_mae_first_batch": 0.0,
                "control/replay_action_max_first_batch": 0.0,
                "control/replay_prompt_max_first_batch": 0.0,
            }
            if frames:
                row.update({
                    f"loss/measurement_{name}": float(value) / frames
                    for name, value in zip(measurement_names, measurement_sums.cpu().tolist())
                })
            action_denominator = max(float(control_count.cpu()), 1.0)
            geometry_denominator = max(float(masked_count.cpu()), 1.0)
            values = control_sums.cpu().tolist()
            for name in ("action", "predicted_action_mae"):
                row[f"control/{name}"] = values[control_names.index(name)] / action_denominator
            for name in ("geometry", "geometry_position", "geometry_rotation", "geometry_goal", "geometry_hand_box"):
                row[f"control/{name}"] = values[control_names.index(name)] / geometry_denominator
            if replay_stats is not None:
                row.update({
                    "control/replay_action_mae_first_batch": replay_stats[0],
                    "control/replay_action_max_first_batch": replay_stats[1],
                    "control/replay_prompt_max_first_batch": replay_stats[2],
                })
            return row

        for cpu_batch in dataset.iter_batches(
            "train", batch_size=args.batch_size, chunk_length=args.chunk_length,
            shuffle=True, seed=args.seed + epoch - 1,
        ):
            batch = dict(cpu_batch)
            for key in ("depth", "proprio", "state", "last_action", "targets", "mask", "reset", "invisible_age"):
                batch[key] = tree_map(lambda tensor: tensor.to(device), batch[key])
            if "geometry" in batch:
                batch["geometry"] = batch["geometry"].to(device)
            if "control" in batch:
                batch["control"] = tree_map(lambda tensor: tensor.to(device), batch["control"])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
                prediction, hidden = model(
                    batch["depth"], batch["proprio"], hidden,
                    lengths=batch["lengths"], reset=batch["reset"], geometry=batch.get("geometry"),
                )
            losses = supervised_loss(prediction, batch["targets"], batch["mask"], standard_deviation)
            measurement_losses = None
            if geometry_enabled:
                measurement_losses = geometry_measurement_losses(
                    prediction, batch["targets"], batch["mask"], standard_deviation
                )
            control_losses = None
            if control_enabled:
                control_losses = _selected_control_losses(
                    policy, prediction, batch, standard_deviation, args.control_samples,
                    verify_replay=not replay_verified,
                )
                if control_losses is not None and control_losses["replay_verified"]:
                    replay_verified = True
                    replay_stats = (
                        float(control_losses["replay_mae"].detach()),
                        float(control_losses["replay_max"].detach()),
                        float(control_losses["replay_prompt_max"].detach()),
                    )
            optimization_loss = losses["total"]
            if measurement_losses is not None:
                optimization_loss = optimization_loss + GEOMETRY_MEASUREMENT_WEIGHT * measurement_losses["total"]
            if control_losses is not None:
                optimization_loss = (
                    optimization_loss + args.control_loss_weight * control_losses["action"]
                    + args.control_geometry_weight * control_losses["geometry"]
                )
            if not bool(torch.isfinite(optimization_loss)):
                raise FloatingPointError(f"Nonfinite training loss at epoch={epoch} step={global_step}.")
            optimization_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            if ema is not None:
                ema.update_parameters(model)
            hidden = hidden.detach()
            count = int(batch["mask"].sum())
            sums += torch.stack([losses[name].detach().double() for name in names]) * count
            optimization_sum += optimization_loss.detach().double() * count
            if measurement_losses is not None:
                measurement_sums += torch.stack([measurement_losses[name].detach().double() for name in measurement_names]) * count
            if control_losses is not None:
                selected_count = control_losses["samples"].detach().double()
                selected_masked = control_losses["masked_samples"].detach().double()
                control_count += selected_count
                masked_count += selected_masked
                for index, name in enumerate(control_names):
                    weight = selected_masked if name.startswith("geometry") else selected_count
                    control_sums[index] += control_losses[name].detach().double() * weight
            frames += count
            global_step += 1
            epoch_step += 1
            if epoch_step % args.log_every == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                row = make_train_row()
                training_logger.log(row)
                print(
                    f"[train] epoch={epoch} step={global_step} physical={row['loss/total']:.6f} "
                    f"objective={row['loss/optimization_total']:.6f} lr={row['lr']:.2e} "
                    f"frames/s={row['frames_per_second']:.1f} GPU={row['memory_allocated_mib']:.1f}MiB "
                    f"peak={row['memory_peak_mib']:.1f}MiB", flush=True,
                )
        if not frames:
            raise ValueError("The training split has no usable frames.")
        if control_enabled and not replay_verified:
            raise RuntimeError("Control supervision had no valid frame for the saved-policy replay check.")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_row = make_train_row()
        if epoch_step % args.log_every:
            training_logger.log(train_row)
        evaluation_model = ema.module if ema is not None else model
        validation = validate(
            evaluation_model, dataset, device, standard_deviation, batch_size=args.batch_size,
            chunk_length=args.chunk_length, amp=args.amp, split="val",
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
            "train": train_row["loss/optimization_total"], "validation": score,
            "position": validation["overall/all/position_rmse_m"],
            "rotation": validation["overall/all/rotation_geodesic_deg"],
        })
        converged = bool(
            args.convergence_window and epoch >= args.min_epochs and bad_epochs >= args.patience
            and _convergence(convergence_history, args.convergence_window, args.convergence_tolerance)
        )
        current_policy_digest = frozen_policy_digest(policy) if policy is not None else None
        if policy is not None and current_policy_digest != policy_digest_start:
            raise RuntimeError("Frozen policy actor/backward/normalizer weights changed during estimator training.")
        payload = {
            "schema_version": 2, "epoch": epoch, "step": global_step,
            "model": evaluation_model.state_dict(), "train_model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "ema": ema.state_dict() if ema is not None else None,
            "convergence_history": convergence_history, "converged": converged,
            "config": config, "normalization": normalization, "split": dataset.split_info,
            "validation": validation, "best_validation_loss": best_loss,
            "epochs_without_improvement": bad_epochs,
            "frozen_policy_digest_initial": policy_digest_start,
            "frozen_policy_digest_current": current_policy_digest,
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        _write_checkpoint(checkpoint_dir / "latest.pt", payload)
        if improved:
            _write_checkpoint(checkpoint_dir / "best.pt", payload)
        print(
            f"[epoch] {epoch}/{args.epochs} train_physical={train_row['loss/total']:.6f} "
            f"train_objective={train_row['loss/optimization_total']:.6f} val_loss={score:.6f} "
            f"position_RMSE={validation['overall/all/position_rmse_m']:.5f}m "
            f"rotation={validation['overall/all/rotation_geodesic_deg']:.3f}deg "
            f"lr={train_row['lr']:.2e} frames/s={train_row['frames_per_second']:.1f} "
            f"GPU_peak={train_row['memory_peak_mib']:.1f}MiB best={best_loss:.6f} patience={bad_epochs}/{args.patience}",
            flush=True,
        )
        if converged or (not args.convergence_window and epoch >= args.min_epochs and bad_epochs >= args.patience):
            stop_reason = "stable_convergence" if converged else "early_stopping"
            print(f"[state-estimator] {'stable convergence' if converged else 'early stopping'} after epoch {epoch}.", flush=True)
            break
    summary = {
        "last_epoch": last_epoch, "converged": converged, "stop_reason": stop_reason,
        "best_validation_loss": best_loss, "convergence_window": args.convergence_window,
        "convergence_tolerance": args.convergence_tolerance, "recent_relative_std_limit": 0.05,
        "convergence_train_metric": "weighted optimization total including active geometry/control auxiliaries",
        "checkpoint_selection_metric": "validation/loss/total using original physical supervised loss only",
        "frozen_policy_digest_initial": policy_digest_start,
        "frozen_policy_digest_final": frozen_policy_digest(policy) if policy is not None else None,
    }
    (work_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Supervised stateful object-state estimation with optional geometry/control auxiliaries.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/object_state_v3"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/object_state_g14"))
    parser.add_argument("--extra-train-root", dest="extra_train_roots", action="append", type=Path, default=[])
    parser.add_argument("--work-dir", type=Path, default=Path("runs/object_state_estimator"))
    parser.add_argument("--resume", action="store_true", help="Continue work-dir/checkpoint/latest.pt at the next epoch.")
    parser.add_argument("--initialize-from", type=Path, default=None, help="Warm-start from weights/normalization in a checkpoint, with a new work-dir.")
    parser.add_argument("--evaluate-only", action="store_true", help="Run one offline val/test pass without training or checkpoint selection.")
    parser.add_argument("--evaluation-split", choices=("val", "test"), default="val")
    parser.add_argument("--evaluation-output", type=Path, default=None)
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
    parser.add_argument("--geometry-measurement", action="store_true")
    parser.add_argument("--control-loss-weight", type=float, default=0.0)
    parser.add_argument("--control-geometry-weight", type=float, default=0.0)
    parser.add_argument("--policy-checkpoint", type=Path, default=Path("tasks/common/checkpoint_ref/checkpoint"))
    parser.add_argument("--control-samples", type=int, default=32)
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
