"""Offline recurrent behavior cloning and mutually exclusive distillation ablations."""

from __future__ import annotations

import argparse
import hashlib
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .agents.buffers.student_dataset import StudentDataset
from .agents.student import StudentActor
from .agents.student_distillation import checkpoint_sha256
from .agents.utils import set_seed_everywhere
from .utils.helpers import augment_depth


_INPUT_FIELDS = ("robot_state", "last_action", "history_actor", "depth", "z")
_TARGET_FIELDS = ("raw_action", "current_action")
_METHODS = ("baseline", "counterfactual", "feature", "fb_value", "counterfactual_fb_value")


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher-model-dir")
    source.add_argument("--resume")
    parser.add_argument("--dataset-roots", nargs="+", required=True)
    parser.add_argument("--work-dir")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--max-grad-norm", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--action-target", choices=_TARGET_FIELDS)
    parser.add_argument("--distillation-method", choices=_METHODS)
    parser.add_argument("--teacher-checkpoint-dir")
    parser.add_argument("--counterfactual-root")
    parser.add_argument("--counterfactual-k", type=int)
    parser.add_argument("--lambda-cf", type=float)
    parser.add_argument("--lambda-feature", type=float)
    parser.add_argument("--lambda-fb", type=float)
    parser.add_argument("--depth-augmentation", action="store_true", default=None)
    return parser.parse_args()


def _collate_episodes(episodes, *, teacher_q_cache=None):
    lengths = torch.tensor([episode["z"].shape[0] for episode in episodes], dtype=torch.long)
    fields = [*_INPUT_FIELDS, *_TARGET_FIELDS]
    if "counterfactual_z" in episodes[0]:
        fields.extend(("counterfactual_z", "counterfactual_action"))
    padded = {key: pad_sequence([episode[key] for episode in episodes], batch_first=True) for key in fields}
    if "teacher_observation" in episodes[0]:
        padded["teacher_observation"] = {
            key: pad_sequence([episode["teacher_observation"][key] for episode in episodes], batch_first=True)
            for key in episodes[0]["teacher_observation"]
        }
    if teacher_q_cache is not None:
        teacher_q_flat, teacher_q_offsets = teacher_q_cache
        episode_indices = [episode["episode_index"] for episode in episodes]
        padded["teacher_q"] = pad_sequence(
            [teacher_q_flat[teacher_q_offsets[index]:teacher_q_offsets[index + 1]] for index in episode_indices], batch_first=True
        )
    return padded, lengths


def main():
    args = _parse_args()
    checkpoint = None
    start_epoch = 1
    defaults = {
        "batch_size": 8, "sequence_length": 64, "learning_rate": 1e-4,
        "epochs": 100, "weight_decay": 1e-4, "max_grad_norm": 1.0,
        "seed": 4728, "device": "cuda:0", "action_target": "raw_action",
        "distillation_method": "baseline", "counterfactual_k": 4,
        "lambda_cf": 1.0, "lambda_feature": 0.1, "lambda_fb": 0.01,
        "depth_augmentation": False,
        "work_dir": "runs/student_bc",
    }
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        saved = checkpoint["training_config"]
        fixed = (
            "batch_size", "sequence_length", "weight_decay", "max_grad_norm",
            "seed", "action_target", "distillation_method", "counterfactual_k",
            "lambda_cf", "lambda_feature", "lambda_fb", "depth_augmentation",
        )
        for key in fixed:
            requested = getattr(args, key)
            if requested is not None and requested != saved[key]:
                raise ValueError(f"Resume cannot change {key}: {saved[key]!r}")
            setattr(args, key, saved[key])
        for key in ("epochs", "device", "learning_rate", "teacher_checkpoint_dir", "counterfactual_root"):
            if getattr(args, key) is None:
                setattr(args, key, saved[key])
        if args.work_dir is None:
            args.work_dir = str(Path(args.resume).resolve().parent)
    else:
        for key, value in defaults.items():
            if getattr(args, key) is None:
                setattr(args, key, value)
        if args.teacher_checkpoint_dir is None:
            args.teacher_checkpoint_dir = str(Path(args.teacher_model_dir).parent)

    method = args.distillation_method
    use_cf = method in ("counterfactual", "counterfactual_fb_value")
    use_fb = method in ("fb_value", "counterfactual_fb_value")
    if method != "baseline" and args.action_target != "raw_action":
        raise ValueError("All distillation ablations use raw_action supervision.")
    if use_cf and args.counterfactual_root is None:
        raise ValueError("Counterfactual training requires --counterfactual-root.")

    dataset = StudentDataset(
        args.dataset_roots,
        teacher_observation=method == "feature" or use_fb,
        counterfactual_root=args.counterfactual_root if use_cf else None,
    )
    teacher_hash = checkpoint_sha256(args.teacher_checkpoint_dir)
    if checkpoint is not None and checkpoint["teacher_checkpoint_sha256"] != teacher_hash:
        raise ValueError("Resume Teacher checkpoint differs from the original initialization.")
    if use_cf:
        source_keys = {f"{path.parent.name}/{path.name}" for path in dataset.episode_paths}
        bank_keys = {row["episode"] for row in dataset._cf_manifest["train_episode_manifest"]}
        if source_keys != bank_keys:
            raise ValueError("Counterfactual bank must come from exactly the current training episodes.")
        if teacher_hash != dataset._cf_manifest["teacher_checkpoint_sha256"]:
            raise ValueError("Counterfactual labels were generated by a different Teacher checkpoint.")
    episode_paths = [str(path) for path in dataset.episode_paths]
    training_config = vars(args).copy()
    set_seed_everywhere(args.seed)
    if checkpoint is None:
        student = StudentActor.from_checkpoint(args.teacher_model_dir)
        model_config = student.get_config()
        history = []
    else:
        model_config = checkpoint["model_config"]
        student = StudentActor.from_config(model_config)
        student.load_state_dict(checkpoint["student_state_dict"], strict=True)
        start_epoch = checkpoint["completed_epoch"] + 1
        history = checkpoint["history"]

    device = torch.device(args.device)
    student = student.to(device=device, dtype=torch.float32).train()
    if start_epoch > args.epochs:
        raise ValueError("Resume epoch exceeds total epochs.")
    parameters = tuple(parameter for parameter in student.parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate
    teacher = None
    if method == "feature" or use_fb:
        from .agents.student_distillation import FrozenTeacher
        teacher = FrozenTeacher.from_checkpoint(args.teacher_checkpoint_dir, device)

    teacher_q_cache = None
    if use_fb:
        cache_started = time.perf_counter()
        teacher_q_parts = []
        teacher_q_offsets = [0]
        cached_frames = 0
        with torch.no_grad():
            for episode_index in range(len(dataset)):
                episode = dataset[episode_index]
                episode_q = []
                episode_length = episode["z"].shape[0]
                for start in range(0, episode_length, 512):
                    end = min(start + 512, episode_length)
                    teacher_obs = {
                        key: value[start:end]
                        for key, value in episode["teacher_observation"].items()
                    }
                    q_teacher = teacher.value(
                        teacher_obs, episode["z"][start:end], episode["raw_action"][start:end]
                    )
                    episode_q.append(q_teacher.detach().to(device="cpu", dtype=torch.float32))
                teacher_q_parts.append(torch.cat(episode_q, dim=0))
                teacher_q_offsets.append(teacher_q_offsets[-1] + episode_length)
                cached_frames += episode_length
        teacher_q_cache = (torch.cat(teacher_q_parts, dim=0), teacher_q_offsets)
        del teacher_q_parts
        training_config["fb_teacher_q_cache"] = "fp32-per-episode-chunk512"
        print(
            f"cached_teacher_q episodes={len(dataset)} frames={cached_frames} "
            f"seconds={time.perf_counter() - cache_started:.2f}", flush=True,
        )

    source_root = Path(__file__).parent
    source_hashes = {
        str(path.relative_to(source_root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            Path(__file__), source_root / "agents/student.py",
            source_root / "agents/buffers/student_dataset.py",
            source_root / "agents/student_distillation.py",
            source_root / "utils/helpers.py",
        )
    }
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()
        set_seed_everywhere(args.seed + epoch)
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed + epoch),
            collate_fn=(
                partial(_collate_episodes, teacher_q_cache=teacher_q_cache) if use_fb else _collate_episodes
            ),
            num_workers=args.num_workers,
            **({"multiprocessing_context": "spawn", "prefetch_factor": 1} if args.num_workers > 0 else {}),
        )
        student.train()
        squared_error_total = 0.0
        auxiliary_total = {"counterfactual": 0.0, "feature": 0.0, "fb_value": 0.0}
        q_teacher_total = q_student_total = 0.0
        valid_frames_total = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for batch, lengths_cpu in loader:
            max_length = int(lengths_cpu.max())
            if args.depth_augmentation:
                delay = torch.randint(0, 3, (len(lengths_cpu), 1))
                time_index = (torch.arange(max_length)[None, :] - delay).clamp_min(0)
                batch["depth"] = batch["depth"][torch.arange(len(lengths_cpu))[:, None], time_index]
            for key in (*_INPUT_FIELDS, *_TARGET_FIELDS):
                batch[key] = batch[key].to(device=device, dtype=torch.float32)
            if use_cf:
                batch["counterfactual_z"] = batch["counterfactual_z"].to(device=device, dtype=torch.float32)
                batch["counterfactual_action"] = batch["counterfactual_action"].to(device=device, dtype=torch.float32)
            if teacher is not None:
                batch["teacher_observation"] = {
                    key: value.to(device=device, dtype=torch.float32)
                    for key, value in batch["teacher_observation"].items()
                }
            if use_fb:
                batch["teacher_q"] = batch["teacher_q"].to(device=device, dtype=torch.float32)
            hidden = torch.zeros(student.gru.num_layers, len(lengths_cpu), student.gru.hidden_size, device=device)
            for start in range(0, max_length, args.sequence_length):
                active_cpu = torch.nonzero(lengths_cpu > start, as_tuple=False).flatten()
                end = min(start + args.sequence_length, max_length)
                active = active_cpu.to(device)
                inputs = {
                    key: batch[key][:, start:end].index_select(0, active)
                    for key in _INPUT_FIELDS
                }
                if args.depth_augmentation:
                    inputs["depth"] = augment_depth(inputs["depth"])
                target = batch[args.action_target][:, start:end].index_select(0, active)
                if args.action_target == "current_action":
                    target = target / 5.0
                active_hidden = hidden.index_select(1, active)
                remaining = lengths_cpu.index_select(0, active_cpu).to(device) - start
                valid_mask = torch.arange(end - start, device=device)[None, :] < remaining[:, None]
                valid_frames = valid_mask.sum()
                optimizer.zero_grad(set_to_none=True)

                if use_cf:
                    z_cf = batch["counterfactual_z"][:, start:end].index_select(0, active)
                    action_cf = batch["counterfactual_action"][:, start:end].index_select(0, active)
                    if z_cf.shape[-2] != args.counterfactual_k:
                        raise ValueError("Sidecar K differs from --counterfactual-k.")
                    obs, memory, next_hidden = student.encode(
                        inputs["robot_state"], inputs["last_action"], inputs["history_actor"], inputs["depth"], active_hidden
                    )
                    all_z = torch.cat((inputs["z"].unsqueeze(-2), z_cf), dim=-2)
                    all_prediction = student.action_from_encoding(obs, memory, all_z)
                    prediction, prediction_cf = all_prediction[..., 0, :], all_prediction[..., 1:, :]
                elif method == "feature":
                    prediction, next_hidden, feature = student(**inputs, hidden=active_hidden, return_features=True)
                else:
                    prediction, next_hidden = student(**inputs, hidden=active_hidden)
                squared_sum = ((prediction - target).square() * valid_mask.unsqueeze(-1)).sum()
                loss_bc = squared_sum / (valid_frames * student.action_dim)
                loss = loss_bc
                chunk_losses = {}

                if use_cf:
                    auxiliary = F.mse_loss(prediction_cf[valid_mask], action_cf[valid_mask])
                    chunk_losses["counterfactual"] = auxiliary.detach().item()
                    loss = loss + args.lambda_cf * auxiliary
                if teacher is not None:
                    teacher_obs = {
                        key: value[:, start:end].index_select(0, active)[valid_mask]
                        for key, value in batch["teacher_observation"].items()
                    }
                    z = inputs["z"][valid_mask]
                    if method == "feature":
                        teacher_feature = teacher.features(teacher_obs, z)
                        auxiliary = F.mse_loss(feature[valid_mask], teacher_feature.float())
                        chunk_losses["feature"] = auxiliary.detach().item()
                        loss = loss + args.lambda_feature * auxiliary
                    else:
                        q_teacher = batch["teacher_q"][:, start:end].index_select(0, active)[valid_mask]
                        q_student = teacher.value(teacher_obs, z, prediction[valid_mask])
                        auxiliary = F.relu(q_teacher - q_student).mean()
                        chunk_losses["fb_value"] = auxiliary.detach().item()
                        loss = loss + args.lambda_fb * auxiliary
                        q_teacher_total += q_teacher.detach().sum().item()
                        q_student_total += q_student.detach().sum().item()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                hidden.index_copy_(1, active, next_hidden.detach())
                frames = int(valid_frames.item())
                squared_error_total += squared_sum.detach().item()
                for name, value in chunk_losses.items():
                    auxiliary_total[name] += value * frames
                valid_frames_total += frames

        mse = squared_error_total / (valid_frames_total * student.action_dim)
        components = {name: value / valid_frames_total for name, value in auxiliary_total.items()}
        weighted_auxiliary = (
            args.lambda_cf * components["counterfactual"]
            + args.lambda_feature * components["feature"]
            + args.lambda_fb * components["fb_value"]
        )
        elapsed = time.perf_counter() - started
        record = {
            "epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
            "train_mse": mse, "train_rmse": mse ** 0.5,
            "counterfactual_loss": components["counterfactual"],
            "feature_loss": components["feature"],
            "fb_loss": components["fb_value"],
            "weighted_auxiliary_loss": weighted_auxiliary,
            "total_loss": mse + weighted_auxiliary,
            "teacher_q": q_teacher_total / valid_frames_total if use_fb else None,
            "student_q": q_student_total / valid_frames_total if use_fb else None,
            "frames": valid_frames_total, "seconds": elapsed, "frames_per_second": valid_frames_total / elapsed,
            "peak_gpu_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0,
        }
        history.append(record)
        q_log = (
            f"teacher_q={q_teacher_total / valid_frames_total:.6f} "
            f"student_q={q_student_total / valid_frames_total:.6f} "
            if use_fb else ""
        )
        print(
            f"epoch={epoch} method={method} train_mse={mse:.8f} train_rmse={mse ** 0.5:.8f} "
            f"cf_loss={components['counterfactual']:.8f} feature_loss={components['feature']:.8f} "
            f"fb_loss={components['fb_value']:.8f} weighted_auxiliary_loss={weighted_auxiliary:.8f} "
            f"{q_log}"
            f"seconds={elapsed:.2f} frames_per_second={record['frames_per_second']:.2f} "
            f"gpu_gib={record['peak_gpu_memory_gib']:.2f}", flush=True,
        )
        if epoch % 10 == 0 or epoch == args.epochs:
            payload = {
                "student_state_dict": student.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "completed_epoch": epoch, "training_config": training_config, "model_config": model_config,
                "dataset_episode_paths": episode_paths, "history": history, "source_sha256": source_hashes,
                "teacher_checkpoint_sha256": teacher_hash,
            }
            if epoch % 10 == 0:
                torch.save(payload, work_dir / f"epoch_{epoch:04d}.pt")
            if epoch == args.epochs:
                torch.save(payload, work_dir / "final.pt")


if __name__ == "__main__":
    main()
