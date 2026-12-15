"""Cumulative Exp01 and recent-weighted DAgger on the same frozen-backbone Student."""

import csv
import hashlib
import math
import random
from types import SimpleNamespace

import torch
from torch.nn.utils.rnn import pad_sequence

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


def replay_batches(pool, width, rng, length):
    """Keep one causal cursor per slot. Refill from the task with fewest assigned frames."""
    frames = dict.fromkeys(pool, 0)
    queued = {task: [] for task in pool}

    def stream():
        while True:
            task = min(frames, key=frames.get)
            if not queued[task]:
                queued[task] = list(pool[task])
                rng.shuffle(queued[task])
            episode = queued[task].pop()
            frames[task] += len(episode["z"])
            # A new slot starts at frame zero, never at a random offset with empty memory.
            boundaries = episode["terminated"] | episode["truncated"]
            first = 0
            for stop in (boundaries[:-1].nonzero().flatten() + 1).tolist() + [len(boundaries)]:
                for start in range(first, stop, length):
                    yield task, episode, slice(start, min(start + length, stop)), start == first
                first = stop

    slots = [stream() for _ in range(width)]
    while True:
        yield [next(slot) for slot in slots]


def train_recent(student, optimizer, parameters, items, paths, offline, recent, args, device):
    """Weighted source MSE. Two consecutive TBPTT batches per optimizer update."""
    pools = {name: {} for name in ("offline", "recent", "history")}
    for path, item in zip(paths, items):
        source = "recent" if path in recent else "offline" if path in offline else "history"
        pools[source].setdefault(path.parent.name, []).append(item)

    # Until round four, redistribute the missing history weight proportionally.
    if pools["history"]:
        widths, weights = (2, 4, 2), (0.30, 0.50, 0.20)
    else:
        del pools["history"]
        widths, weights = (4, 4), (0.375, 0.625)
    recent_frames = sum(len(item["z"]) for items_by_task in pools["recent"].values() for item in items_by_task)
    accumulation = 2
    updates = math.ceil(2 * recent_frames / (widths[1] * args.sequence_length * accumulation))
    updates = min(400, max(200, updates))
    rng = random.Random(args.seed)
    streams = [
        replay_batches(pool, width, rng, args.sequence_length)
        for pool, width in zip(pools.values(), widths)
    ]
    counts = {source: dict.fromkeys(pool, 0) for source, pool in pools.items()}
    squared = torch.zeros(len(pools), device=device)
    weighted_loss = torch.zeros((), device=device)
    coefficients = torch.tensor(weights, device=device)
    hidden = torch.zeros(args.batch_size, 256, device=device)
    student.train()
    for step in range(updates):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accumulation):
            batch = []
            for source, stream in zip(pools, streams):
                for task, episode, span, reset in next(stream):
                    counts[source][task] += span.stop - span.start
                    if reset:
                        hidden[len(batch)].zero_()
                    batch.append((episode, span))
            lengths = torch.tensor([span.stop - span.start for _, span in batch])
            obs = {
                key: pad_sequence([item["observation"][key][span] for item, span in batch], batch_first=True).to(device)
                for key in batch[0][0]["observation"]
            }
            z = pad_sequence([item["z"][span] for item, span in batch], batch_first=True).to(device)
            target = pad_sequence([item["raw_action"][span] for item, span in batch], batch_first=True).to(device)
            predicted, next_hidden = student(obs, z, hidden=hidden, lengths=lengths)
            hidden = next_hidden.detach()
            valid = torch.arange(z.shape[1], device=device)[None, :] < lengths.to(device)[:, None]
            error = (predicted - target).square().mean(dim=-1)
            sums = torch.stack([part.sum() for part in (error * valid).split(widths)])
            sizes = torch.stack([part.sum() for part in valid.split(widths)])
            loss = ((sums / sizes) * coefficients).sum()
            (loss / accumulation).backward()
            squared += sums.detach()
            weighted_loss += loss.detach()
        torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
        optimizer.step()
        if (step + 1) % 100 == 0 or step + 1 == updates:
            print(f"[fine] update {step + 1}/{updates}", flush=True)

    row = {
        "updates": updates, "accumulation": accumulation, "recent_pool_frames": recent_frames,
        "weighted_mse": weighted_loss.item() / (updates * accumulation),
    }
    for source, weight, total in zip(pools, weights, squared.tolist()):
        frames = sum(counts[source].values())
        row[f"{source}_weight"] = weight
        row[f"{source}_frames"] = frames
        row[f"{source}_rmse"] = math.sqrt(total / frames)
        for task, count in counts[source].items():
            row[f"{source}_{task}_frames"] = count
    row["recent_passes"] = row["recent_frames"] / recent_frames
    return row


def train_round(checkpoint, policy_version, paths, output, group, cache_dir, *, recent=None, action_mode="probability"):
    """One frozen collection policy per round. The optimizer continues across rounds."""
    stage = output / f"group_{group + 1:02d}"
    stage.mkdir(parents=True, exist_ok=True)
    latest, final = stage / "latest.pt", stage / "final.pt"
    fine = recent is not None
    method = "fine" if fine else "exp01"
    args = SimpleNamespace(
        batch_size=8, sequence_length=64, seed=4728 + group, epochs=1 if fine else 20,
        action_target="raw_action", lr=5e-5 if fine else 1e-4, weight_decay=1e-4, max_grad_norm=1.0,
    )
    dataset = StudentDataset(episode_paths=paths)
    if len(dataset) != 270 + (12 if fine else 90) * (group + 1):
        raise ValueError("Incomplete or duplicated DAgger episode pool")
    episode_paths = [str(path) for path in dataset.episode_paths]
    config = {
        **vars(args), "method": method, "precision": "float32",
        "source_checkpoint": str(checkpoint), "policy_version": policy_version,
    }
    if fine:
        config["action_mode"] = action_mode
    set_seed_everywhere(args.seed)
    source = final if final.exists() else latest if latest.exists() else checkpoint
    saved = torch.load(source, map_location="cpu", weights_only=False)
    start = 0
    history = []
    if source != checkpoint:
        if fine and saved["recent_paths"] != sorted(map(str, recent)):
            raise ValueError(f"Recent replay window changed: {source}")
        if saved["train_config"] != config or saved["episode_paths"] != episode_paths:
            raise ValueError(f"Checkpoint does not match the current round: {source}")
        start = saved["stage_epoch"]
        history = saved["history"]
    if not fine and saved["epoch"] != 100 + group * args.epochs + start:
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

    print(f"[{method}] round {group + 1} | {len(dataset)} episodes | preparing cache", flush=True)
    items = cached_episodes(dataset, cache_dir)
    for epoch in range(start + 1, args.epochs + 1):
        if fine:
            # The runner appends online rounds after the 270 immutable Teacher paths.
            row = train_recent(
                student, optimizer, parameters, items, dataset.episode_paths,
                {path.resolve() for path in paths[:270]}, {path.resolve() for path in recent}, args, device,
            )
            print(f"[fine] round {group + 1} | weighted MSE {row['weighted_mse']:.8f} | "
                  f"recent passes {row['recent_passes']:.2f}", flush=True)
        else:
            mse, frames = train_epoch(student, items, optimizer, parameters, args, device, epoch)
            row = {"epoch": epoch, "train_mse": mse, "train_rmse": math.sqrt(mse), "frames": frames}
            print(f"[Exp01] round {group + 1}/4 | epoch {epoch}/{args.epochs} | "
                  f"frames {frames} | MSE {mse:.8f} | RMSE {math.sqrt(mse):.8f}", flush=True)
        history.append(row)
        with (stage / "train_metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        payload = {
            "student": student.state_dict(), "optimizer": optimizer.state_dict(),
            "model_config": saved["model_config"], "obs_space": saved["obs_space"],
            "teacher_source": saved["teacher_source"], "train_config": config,
            "episode_paths": episode_paths, "history": history, "stage_epoch": epoch,
            "epoch": saved["epoch"] if fine else 100 + group * args.epochs + epoch,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device),
        }
        if fine:
            payload["dagger_round"] = group + 1
            payload["recent_paths"] = sorted(map(str, recent))
        save_checkpoint(latest, payload)
    latest.replace(final)
    return final
