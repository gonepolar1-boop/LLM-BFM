"""Official Reward-to-Z on the training replay, then same-z Teacher relabeling.

The scalar rewards below are explicit experiment choices. Only training episodes
form the inference distribution; validation/test states never determine z.
Original HDF5 files remain read-only. Counterfactual labels live in a sidecar tree.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import h5py
import numpy as np
import torch

from humanoidverse.utils.torch_utils import quat_mul, quat_rotate
from student.teacher_query import TeacherQuery
from student.train_bc import sha256, write_json


TASKS = ("push_box", "carry_box", "kick_box")


def teacher_observation(file, section, device="cpu", policy=True):
    state_context = "policy_state_context" if policy else "object_context"
    privileged_context = "policy_privileged_context" if policy else "object_context"
    return {
        "state": torch.as_tensor(np.concatenate([file["state"][section], file[state_context][section]], -1), device=device),
        "privileged_state": torch.as_tensor(
            np.concatenate([file["privileged_self"][section], file[privileged_context][section]], -1), device=device,
        ),
        "last_action": torch.as_tensor(file["last_action"][section], device=device),
        "history_actor": torch.as_tensor(file["history_actor"][section], device=device),
    }


def scalar_reward(file, task, speed=0.5, goal_sigma=0.5, motion_weight=0.5):
    """Privileged offline reward; it is never a Student observation or online FSM."""
    position = torch.from_numpy(file["object/position"][:]).float()
    velocity = torch.from_numpy(file["object/linear_velocity"][:]).float()
    goal = torch.from_numpy(file["goal_position"][:]).float()
    quat = torch.from_numpy(file["object/quaternion"][:]).float()  # wxyz
    state = torch.from_numpy(file["state"][:])
    delta = goal - position
    direction = torch.nn.functional.normalize(delta[:, :2], dim=-1)
    toward_speed = (velocity[:, :2] * direction).sum(-1)
    distance = torch.linalg.vector_norm(delta if task == "carry_box" else delta[:, :2], dim=-1)
    # Stored pose is the marker/body frame, not the fitted box geom frame.
    box = json.loads(file.attrs["scene_parameters_json"])["box_config"]
    geom_quat = torch.tensor(box["geom_quat_wxyz"], dtype=torch.float32)
    geom_world = quat_mul(quat, geom_quat.expand_as(quat), w_last=False)
    up = quat_rotate(geom_world, torch.tensor([0.0, 0.0, 1.0]).expand(len(quat), -1), w_last=False)[:, 2]
    upright = up.clamp(0, 1) * (-state[:, 60]).clamp(0, 1)
    near_goal = torch.exp(-(distance / goal_sigma).square())
    moving = torch.exp(-((toward_speed - speed) / 0.3).square())
    if task == "carry_box":
        contact = torch.from_numpy(file["physical_contact"][:]).float().min(-1).values
        reward = upright * (near_goal + motion_weight * contact * moving)
    else:
        reward = upright * (near_goal + motion_weight * moving)
    return reward[:, None]


def split_entries(split_dir, split):
    return json.loads((Path(split_dir) / "split.json").read_text())["paths"][split]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--speed", type=float, default=0.5)
    parser.add_argument("--goal-sigma", type=float, default=0.5)
    parser.add_argument("--motion-weight", type=float, default=0.5)
    parser.add_argument("--weighted-reward", action="store_true", help="Use official reward_wr_inference (softmax weighting)")
    parser.add_argument("--infer-only", action="store_true", help="Screen Teacher capability without generating action-label files")
    args = parser.parse_args()
    root, output = Path(args.dataset_root), Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("Use a new reward-label version directory")
    teacher = TeacherQuery.from_checkpoint(args.teacher_checkpoint, task="carry", device=args.device)
    teacher.model.cfg = teacher.model.cfg.model_copy(update={"inference_batch_size": args.batch_size})
    entries = {split: split_entries(args.split_dir, split) for split in ("train", "val", "test")}
    manifest = {"arguments": vars(args), "inference_split": "train", "labels": [], "latents": {},
                "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "teacher_sha256": sha256(Path(args.teacher_checkpoint) / "model/model.safetensors"),
                "split_sha256": sha256(Path(args.split_dir) / "split.json"),
                "reward_definition": "upright*(exp(-(goal_distance/sigma)^2)+motion_weight*motion_score[carry:bilateral_contact])",
                "upright_frame": "world marker quaternion multiplied by box_config.geom_quat_wxyz",
                "valid_for_training": not args.infer_only,
                "teacher_observation_contract": "raw physical observation; no saved FSM masks or forced policy contacts",
                "z_source": "official frozen model.reward_inference, no LOGO or Backward in deployed Student"}
    for task in TASKS:
        observations, rewards = [], []
        for relative in entries["train"]:
            path = root / relative
            if path.parent.name != task:
                continue
            with h5py.File(path) as file:
                observations.append(teacher_observation(file, slice(None), policy=False))
                rewards.append(scalar_reward(file, task, args.speed, args.goal_sigma, args.motion_weight))
        observation = {key: torch.cat([item[key] for item in observations]) for key in observations[0]}
        reward = torch.cat(rewards)
        if not torch.isfinite(reward).all() or not bool(reward.max() > 0):
            raise ValueError(f"{task}: reward is nonfinite or identically zero; no valid Reward-to-Z can be inferred")
        with torch.inference_mode():
            inference = teacher.model.reward_wr_inference if args.weighted_reward else teacher.model.reward_inference
            z = inference(observation, reward).detach()
        if not torch.isfinite(z).all() or float(z.norm()) < 1e-6:
            raise ValueError(f"{task}: Reward inference produced an invalid canonical latent")
        np.save(output / f"{task}_z.npy", z.cpu().numpy())
        manifest["latents"][task] = {"file": f"{task}_z.npy", "sha256": sha256(output / f"{task}_z.npy"),
                                     "training_frames": len(reward), "reward_mean": float(reward.mean()),
                                     "reward_max": float(reward.max()), "norm": float(z.norm())}
        del observation, observations, reward, rewards
        if args.infer_only:
            continue
        for split, paths in entries.items():
            for relative in paths:
                source = root / relative
                if source.parent.name != task:
                    continue
                destination = output / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with h5py.File(source, "r") as file, h5py.File(destination, "x") as labels:
                    n = int(file.attrs["num_steps"])
                    labels.attrs.update({"source_sha256": sha256(source), "task": task, "split": split,
                                         "finalized": 0, "num_steps": n, "latent_source": "reward"})
                    for name, width in (("z", 256), ("raw_action", 29), ("actor_prompt", 256)):
                        labels.create_dataset(name, (n, width), dtype="float32", chunks=(min(64, n), width), compression="lzf")
                    for begin in range(0, n, args.batch_size):
                        section = slice(begin, min(begin + args.batch_size, n))
                        observation = teacher_observation(file, section, args.device, policy=False)
                        batch_z = z.expand(section.stop - begin, -1)
                        with torch.inference_mode():
                            result = teacher.query_with_prompt(observation, batch_z)
                        labels["z"][section] = batch_z.cpu().numpy()
                        labels["raw_action"][section] = result["action"].float().cpu().numpy()
                        labels["actor_prompt"][section] = result["prompt"].float().cpu().numpy()
                    labels.attrs["finalized"] = 1
                manifest["labels"].append({"path": str(destination.relative_to(output)), "split": split,
                                            "sha256": sha256(destination), "frames": n})
                print(f"[reward-label] {task} {split} {source.name} {n}", flush=True)
        write_json(output / "progress.json", manifest)
    write_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
