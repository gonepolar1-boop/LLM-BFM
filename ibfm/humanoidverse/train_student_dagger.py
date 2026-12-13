"""Exp01: continue BC on all offline episodes and all DAgger rounds so far."""

import csv
import hashlib
import math
from types import SimpleNamespace

import torch

from humanoidverse.agents.buffers.student_dataset import StudentDataset
from humanoidverse.agents.envs.utils.gym_spaces import json_to_space
from humanoidverse.agents.student import StudentActorConfig
from humanoidverse.agents.utils import set_seed_everywhere
from humanoidverse.train_student_bc import save_checkpoint, train_epoch


def cached_episodes(dataset, cache_dir):
    """Preprocess each schema-3 episode once, keeping the StudentDataset ordering."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for i, path in enumerate(dataset.episode_paths):
        stat = path.stat()
        key = hashlib.sha256(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()
        cache = cache_dir / f"{key}.pt"
        if not cache.exists():
            episode = dataset[i]
            save_checkpoint(cache, {
                name: episode[name]
                for name in ("observation", "z", "raw_action", "terminated", "truncated")
            })
        items.append(torch.load(cache, map_location="cpu", mmap=True, weights_only=True))
    return items


def train_round(checkpoint, policy_version, paths, output, group, cache_dir):
    """One frozen collection policy per round. The optimizer continues across rounds."""
    stage = output / f"group_{group + 1:02d}"
    stage.mkdir(parents=True, exist_ok=True)
    latest, final = stage / "latest.pt", stage / "final.pt"
    args = SimpleNamespace(
        batch_size=8, sequence_length=64, seed=4728 + group, epochs=20,
        action_target="raw_action", lr=1e-4, weight_decay=1e-4, max_grad_norm=1.0,
    )
    # Exp01 uses a single shuffled pool, without source weighting or a FIFO window.
    dataset = StudentDataset(episode_paths=paths)
    if len(dataset) != 270 + 90 * (group + 1):
        raise ValueError("Incomplete or duplicated DAgger episode pool")
    episode_paths = [str(path) for path in dataset.episode_paths]
    config = {
        **vars(args), "method": "exp01", "precision": "float32",
        "source_checkpoint": str(checkpoint), "policy_version": policy_version,
    }
    set_seed_everywhere(args.seed)
    source = final if final.exists() else latest if latest.exists() else checkpoint
    saved = torch.load(source, map_location="cpu", weights_only=False)
    start = 0
    history = []
    if source != checkpoint:
        if saved["train_config"] != config or saved["episode_paths"] != episode_paths:
            raise ValueError(f"Checkpoint does not match the current round: {source}")
        start = saved["stage_epoch"]
        history = saved["history"]
    if saved["epoch"] != 100 + group * args.epochs + start:
        raise ValueError(f"Unexpected checkpoint epoch at {source}")
    if start == args.epochs:
        if source == latest:
            latest.replace(final)
        return final
    if source == final:
        raise ValueError(f"Incomplete round: {source}")

    device = torch.device("cuda")
    cfg = StudentActorConfig(**saved["model_config"])
    student = cfg.build(json_to_space(saved["obs_space"]))
    student.load_state_dict(saved["student"], strict=True)
    # StudentActor freezes the original Actor and normalizer, including in train().
    student.to(device=device, dtype=torch.float32)
    parameters = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    optimizer.load_state_dict(saved["optimizer"])
    for param_group in optimizer.param_groups:
        param_group.update(lr=args.lr, weight_decay=args.weight_decay)
    if start:
        torch.set_rng_state(saved["torch_rng_state"])
        torch.cuda.set_rng_state(saved["cuda_rng_state"], device)

    print(f"[Exp01] round {group + 1}/4 | {len(dataset)} episodes | preparing cache", flush=True)
    items = cached_episodes(dataset, cache_dir)
    for epoch in range(start + 1, args.epochs + 1):
        mse, frames = train_epoch(student, items, optimizer, parameters, args, device, epoch)
        row = {"epoch": epoch, "train_mse": mse, "train_rmse": math.sqrt(mse), "frames": frames}
        history.append(row)
        print(f"[Exp01] round {group + 1}/4 | epoch {epoch}/{args.epochs} | "
              f"frames {frames} | MSE {mse:.8f} | RMSE {math.sqrt(mse):.8f}", flush=True)
        with (stage / "train_metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        payload = {
            "student": student.state_dict(), "optimizer": optimizer.state_dict(),
            "model_config": saved["model_config"], "obs_space": saved["obs_space"],
            "teacher_source": saved["teacher_source"], "train_config": config,
            "episode_paths": episode_paths, "history": history, "stage_epoch": epoch,
            "epoch": 100 + group * args.epochs + epoch,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device),
        }
        save_checkpoint(latest, payload)
    latest.replace(final)
    return final
