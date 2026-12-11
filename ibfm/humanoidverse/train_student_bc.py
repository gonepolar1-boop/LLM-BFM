"""Offline, episode-ordered BC for the frozen-backbone direct-z Student."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from humanoidverse.agents.buffers.student_dataset import StudentDataset
from humanoidverse.agents.envs.utils.gym_spaces import json_to_space, space_to_json
from humanoidverse.agents.student import StudentActor, StudentActorConfig
from humanoidverse.agents.utils import set_seed_everywhere


def train_epoch(student, dataset, optimizer, parameters, args, device, epoch):
    student.train()
    generator = torch.Generator().manual_seed(args.seed + epoch)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=list, generator=generator)
    squared_error, frames = 0.0, 0
    for episodes in loader:
        hidden = torch.zeros(len(episodes), 256, device=device)
        max_steps = max(len(episode["z"]) for episode in episodes)
        cuts = set(range(0, max_steps, args.sequence_length)) | {max_steps}
        # Only physical sequence endings cut history. Discontinuity/z changes do not.
        for episode in episodes:
            endings = episode["terminated"] | episode["truncated"]
            cuts.update((endings[:-1].nonzero(as_tuple=True)[0] + 1).tolist())
        cuts = sorted(cuts)
        for start, stop in zip(cuts[:-1], cuts[1:]):
            active = [i for i, episode in enumerate(episodes) if start < len(episode["z"])]
            reset = [
                i for i in active if start > 0
                and bool(episodes[i]["terminated"][start - 1] | episodes[i]["truncated"][start - 1])
            ]
            if reset:
                hidden[reset] = 0
            indices = torch.tensor(active, dtype=torch.long, device=device)
            lengths = torch.tensor([min(stop, len(episodes[i]["z"])) - start for i in active], dtype=torch.long)
            observation = {
                key: pad_sequence([episodes[i]["observation"][key][start:stop] for i in active], batch_first=True).to(device)
                for key in episodes[0]["observation"]
            }
            z = pad_sequence([episodes[i]["z"][start:stop] for i in active], batch_first=True).to(device)
            target = pad_sequence(
                [episodes[i][args.action_target][start:stop] for i in active], batch_first=True
            ).to(device)
            if args.action_target == "current_action":
                target = target / 5.0
            valid = torch.arange(z.shape[1], device=device)[None, :] < lengths.to(device)[:, None]

            optimizer.zero_grad(set_to_none=True)
            prediction, next_hidden = student(
                observation, z, hidden=hidden.index_select(0, indices), lengths=lengths
            )
            loss = F.mse_loss(prediction[valid], target[valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
            optimizer.step()
            hidden.index_copy_(0, indices, next_hidden.detach())
            squared_error += (prediction.detach()[valid] - target[valid]).square().sum().item()
            frames += int(lengths.sum())
    return squared_error / (frames * 29), frames


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-roots", nargs="+", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher-checkpoint", help="Official agent checkpoint used only for initialization")
    source.add_argument("--resume", help="Restore saved model, optimizer and training settings; epochs is the total goal")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=4728)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--action-target", choices=("raw_action", "current_action"), default="raw_action",
                        help="raw_action is the legacy BC target; current_action is divided by 5")
    args = parser.parse_args()
    saved = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if saved is not None:
        for name in ("batch_size", "sequence_length", "lr", "weight_decay", "max_grad_norm", "seed", "action_target"):
            setattr(args, name, saved["train_config"][name])
    start_epoch = saved["epoch"] if saved is not None else 0
    if args.epochs <= start_epoch:
        parser.error("epochs must exceed the completed checkpoint epoch (or be positive for a new run)")
    if min(args.batch_size, args.sequence_length, args.max_grad_norm) <= 0:
        parser.error("batch-size, sequence-length and max-grad-norm must be positive")
    output = Path(args.output_dir).resolve()
    if saved is None and ((output / "config.json").exists() or any(output.glob("*.pt"))):
        raise FileExistsError("Output already contains a training run; choose a new directory or use --resume.")
    set_seed_everywhere(args.seed)
    device = torch.device(args.device)
    dataset = StudentDataset(args.dataset_roots)
    episode_paths = [str(path) for path in dataset.episode_paths]
    if saved is None:
        student = StudentActor.from_teacher_checkpoint(args.teacher_checkpoint)
        teacher_source = str(Path(args.teacher_checkpoint).resolve())
        history = []
    else:
        if episode_paths != saved["episode_paths"]:
            raise ValueError("Resume requires the same episode list.")
        cfg = StudentActorConfig(**saved["model_config"])
        student = cfg.build(json_to_space(saved["obs_space"]))
        student.load_state_dict(saved["student"], strict=True)
        teacher_source = saved["teacher_source"]
        history = saved["history"]
    student.to(device)
    parameters = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng_state"])
        if device.type == "cuda" and saved["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng_state"], device)

    cwd = Path(__file__).resolve().parents[1]
    train_config = vars(args).copy()
    train_config.update({
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=cwd, text=True).strip()),
        "precision": "float32",
    })
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps({
        "train_config": train_config, "model_config": student.cfg.model_dump(),
        "episode_paths": episode_paths, "teacher_source": teacher_source,
    }, indent=2) + "\n")
    print(f"Episodes: {len(dataset)} | Target: {args.action_target} | Start epoch: {start_epoch + 1}", flush=True)
    for epoch in range(start_epoch + 1, args.epochs + 1):
        mse, frames = train_epoch(student, dataset, optimizer, parameters, args, device, epoch)
        row = {"epoch": epoch, "train_mse": mse, "train_rmse": math.sqrt(mse), "frames": frames}
        history.append(row)
        print(f"Epoch {epoch}/{args.epochs} | Train MSE {mse:.8f} | Train RMSE {math.sqrt(mse):.8f}", flush=True)
        with (output / "train_metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if epoch % 10 == 0 or epoch == args.epochs:
            payload = {
                "student": student.state_dict(), "model_config": student.cfg.model_dump(),
                "obs_space": space_to_json(student.obs_space), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "train_config": train_config, "episode_paths": episode_paths,
                "teacher_source": teacher_source, "history": history,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }
            if epoch % 10 == 0:
                save_checkpoint(output / f"epoch_{epoch:04d}.pt", payload)
            if epoch == args.epochs:
                save_checkpoint(output / "final.pt", payload)
            save_checkpoint(output / "latest.pt", payload)


if __name__ == "__main__":
    main()
