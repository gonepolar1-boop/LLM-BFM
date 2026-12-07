"""Official Reward-to-Z on the training replay, then same-z Teacher relabeling.

The scalar rewards below are explicit experiment choices. Only training episodes
form the inference distribution; validation/test states never determine z.
Original HDF5 files remain read-only. Counterfactual labels live in a sidecar tree.
"""

from __future__ import annotations

import argparse
import hashlib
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


def _teacher_weights_path(checkpoint):
    checkpoint = Path(checkpoint).expanduser().resolve()
    for candidate in (checkpoint / "model.safetensors", checkpoint / "model" / "model.safetensors"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No model.safetensors under Teacher checkpoint {checkpoint}")


def _load_root_replay_sampler():
    """Load the audited root sampler directly, bypassing task overlay shadowing."""
    import importlib.util
    import sys

    sampler_path = Path(__file__).resolve().parents[1] / "humanoidverse" / "carry_speed_latent_sweep.py"
    module_name = "ibfm_root_carry_speed_latent_sweep"
    spec = importlib.util.spec_from_file_location(module_name, sampler_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load official replay sampler at {sampler_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return sampler_path, module.sample_replay_rank


def _reference_num_dof(state):
    """Infer the robot DOF count from the official 34D object-context schema."""
    if state.ndim != 2 or state.shape[-1] < 40 or (state.shape[-1] - 40) % 2:
        raise ValueError(f"Expected [N, 2*num_dof + 40] Carry observation state, got {tuple(state.shape)}")
    num_dof = (state.shape[-1] - 40) // 2
    if num_dof != 29:
        raise ValueError(f"Expected the checkpoint's 29-DOF G1 state, inferred {num_dof} DOFs")
    return num_dof


def _reference_reward(task, aux_rewards, state, num_dof):
    """Compute each task's scalar from official replay reward definitions."""
    if task == "push_box":
        from humanoidverse.push_reward_inference import compute_push_transport_reward

        return compute_push_transport_reward(aux_rewards, state, num_dof=num_dof)[0]
    if task == "carry_box":
        from humanoidverse.carry_phased_reward_inference import compute_transport_reward

        return compute_transport_reward(aux_rewards, state, num_dof=num_dof)[0]
    if task == "kick_box":
        from humanoidverse.minimal_push_reward_inference import compute_minimal_push_reward

        # The repository has no kick-specific reward-to-z function. Keep the
        # official minimal push reward explicitly identified as a proxy below.
        return compute_minimal_push_reward(aux_rewards, state, num_dof=num_dof)[0]
    raise ValueError(f"Unsupported reference reward task: {task}")


def infer_from_reference_buffer(teacher, args, output, manifest):
    """Infer task latents from official raw replay samples without loading the whole buffer."""
    sampler_path, sample_replay_rank = _load_root_replay_sampler()

    buffer_dir = Path(args.reference_buffer).expanduser().resolve()
    config_path = buffer_dir / "config.json"
    replay_path = buffer_dir / "buffer.hdf5"
    if not config_path.is_file() or not replay_path.is_file():
        raise FileNotFoundError(f"Expected config.json and buffer.hdf5 in {buffer_dir}")
    buffer_config = json.loads(config_path.read_text())
    if "TrajectoryDictBufferMultiDim" not in buffer_config.get("__target__", ""):
        raise ValueError("--reference-buffer must be an official TrajectoryDictBufferMultiDim directory")
    if int(buffer_config.get("n_dim", -1)) != 2:
        raise ValueError("--reference-buffer must contain the official n_dim=2 multi-environment replay")

    output_resolved = output.resolve()
    if buffer_dir == output_resolved or buffer_dir in output_resolved.parents or output_resolved in buffer_dir.parents:
        raise ValueError("--output-dir cannot overlap the replay directory")
    if any(output.iterdir()):
        raise FileExistsError("--output-dir must be empty for --reference-buffer to avoid mixing stale labels")

    with h5py.File(replay_path, "r") as replay_file:
        if "truncated" not in replay_file or replay_file["truncated"].ndim != 3:
            raise ValueError("Official replay must contain truncated with shape [time, env, 1]")
        time_count, env_count = map(int, replay_file["truncated"].shape[:2])
    sampled = sample_replay_rank(
        buffer_dir,
        sample_count=args.reference_samples,
        seed=args.seed,
        rank=0,
        include_current_state=True,
    )
    next_observation = sampled["next"]["observation"]
    state = torch.as_tensor(next_observation["state"], dtype=torch.float32)
    current_state = torch.as_tensor(sampled["current_state"], dtype=torch.float32)
    num_dof = _reference_num_dof(state)
    if current_state.shape != state.shape:
        raise ValueError(f"Current and next replay states must align, got {current_state.shape} and {state.shape}")

    object_start = 2 * num_dof + 6
    object_present_index = object_start + 32
    present = (current_state[:, object_present_index] > 0.5) & (state[:, object_present_index] > 0.5)
    present_count = int(present.sum().item())
    if present_count == 0:
        raise ValueError("The seeded replay sample contains no transitions with an object present at t and t+1")
    next_observation = {key: value[present] for key, value in next_observation.items()}
    state = state[present]
    aux_rewards = {key: value[present] for key, value in sampled["aux_rewards"].items()}

    coordinates = np.column_stack(
        [sampled["time_index"].cpu().numpy(), sampled["env_index"].cpu().numpy()]
    ).astype(np.int64, copy=False)
    coordinate_sha256 = hashlib.sha256(np.ascontiguousarray(coordinates).tobytes()).hexdigest()
    reward_specs = {
        "push_box": {
            "function": "humanoidverse.push_reward_inference.compute_push_transport_reward",
            "parameters": {"target_speed": 0.2, "official_defaults": True, "num_dof": "derived_from_state_schema"},
        },
        "carry_box": {
            "function": "humanoidverse.carry_phased_reward_inference.compute_transport_reward",
            "parameters": {"target_speed": 0.8, "official_defaults": True, "num_dof": "derived_from_state_schema"},
        },
        "kick_box": {
            "function": "humanoidverse.minimal_push_reward_inference.compute_minimal_push_reward",
            "status": "proxy_not_kick_specific",
            "proxy_reason": "No kick-specific replay reward-to-z function is defined in the repository.",
            "parameters": {
                "target_speed": 0.25,
                "ground_center_height": 0.186028293,
                "lift_height": 0.35,
                "max_center_height": 0.20,
                "height_sigma": 0.02,
                "speed_sigma": 0.08,
                "official_defaults": True,
                "num_dof": "derived_from_state_schema",
            },
        },
    }
    inference = teacher.model.reward_wr_inference if args.weighted_reward else teacher.model.reward_inference
    for task in TASKS:
        reward = _reference_reward(task, aux_rewards, state, num_dof)
        reward = torch.as_tensor(reward, dtype=torch.float32).reshape(-1, 1)
        if reward.shape[0] != state.shape[0]:
            raise ValueError(f"{task}: reward count does not match present-object replay samples")
        finite_positive = torch.isfinite(reward[:, 0]) & (reward[:, 0] > 0)
        candidate_indices = torch.nonzero(finite_positive, as_tuple=False).reshape(-1)
        if args.reference_topk > 0:
            if candidate_indices.numel() == 0:
                raise ValueError(f"{task}: no positive finite official replay rewards to select")
            selected_count = min(int(args.reference_topk), int(candidate_indices.numel()))
            ranked = torch.topk(reward[candidate_indices, 0], k=selected_count, largest=True).indices
            selected_indices = candidate_indices[ranked]
        else:
            if not torch.isfinite(reward).all() or not bool(reward.max() > 0):
                raise ValueError(f"{task}: official replay reward is nonfinite or identically zero")
            selected_indices = torch.arange(reward.shape[0], device=reward.device)
        selected_reward = reward[selected_indices]
        selected_observation = {key: value[selected_indices] for key, value in next_observation.items()}
        present_sample_indices = torch.nonzero(present, as_tuple=False).reshape(-1)
        selected_full_indices = present_sample_indices[selected_indices]
        selected_coordinates = coordinates[selected_full_indices.cpu().numpy()]
        selected_index_sha256 = hashlib.sha256(
            np.ascontiguousarray(selected_coordinates.astype(np.int64, copy=False)).tobytes()
        ).hexdigest()
        with torch.inference_mode():
            z = inference(selected_observation, selected_reward).detach()
        if not torch.isfinite(z).all() or float(z.norm()) < 1e-6:
            raise ValueError(f"{task}: Reward inference produced an invalid canonical latent")
        latent_path = output / f"{task}_z.npy"
        np.save(latent_path, z.cpu().numpy())
        manifest["latents"][task] = {
            "file": latent_path.name,
            "sha256": sha256(latent_path),
            "sampled_transitions": int(sampled["time_index"].numel()),
            "present_transitions": present_count,
            "positive_finite_reward_candidates": int(candidate_indices.numel()),
            "reference_topk_requested": int(args.reference_topk),
            "selected_reward_samples": int(selected_indices.numel()),
            "selected_sample_coordinate_sha256": selected_index_sha256,
            "reward_mean": float(selected_reward.mean()),
            "reward_max": float(selected_reward.max()),
            "norm": float(z.norm()),
            "reward_definition": reward_specs[task],
        }

    manifest["inference_split"] = "official_replay_buffer"
    manifest["reward_definitions"] = reward_specs
    manifest["reference_distribution"] = {
        "format": "TrajectoryDictBufferMultiDim n_dim=2 HDF5",
        "path": str(buffer_dir),
        "sampler": "ibfm/humanoidverse/carry_speed_latent_sweep.py::sample_replay_rank",
        "sampler_path": str(sampler_path),
        "sampler_sha256": sha256(sampler_path),
        "sampling_design": "uniform over valid replay transitions without replacement",
        "seed": int(args.seed),
        "rank": 0,
        "requested_samples_without_replacement": int(args.reference_samples),
        "reference_topk": int(args.reference_topk),
        "sampled_samples": int(sampled["time_index"].numel()),
        "present_samples_used": present_count,
        "object_presence_filter": "object_present(t) > 0.5 and object_present(t+1) > 0.5; no task_id filtering",
        "next_observation_source": "official replay sample['next']['observation']",
        "reward_source_time": "official replay aux_rewards at transition t",
        "sample_coordinate_sha256": coordinate_sha256,
        "buffer_config_sha256": sha256(config_path),
        "buffer_hdf5_size_bytes": int(replay_path.stat().st_size),
        "buffer_hdf5_mtime_ns": int(replay_path.stat().st_mtime_ns),
        "time_count": time_count,
        "environment_count": env_count,
        "buffer_capacity": int(buffer_config["capacity"]),
        "buffer_cursor": buffer_config.get("_idx"),
        "derived_num_dof": num_dof,
    }
    manifest["teacher_observation_contract"] = (
        "raw official next.observation fields sampled from replay; no Student prompt, backward map, or privileged Student input"
    )
    manifest["z_source"] = (
        "official frozen model.reward_wr_inference" if args.weighted_reward
        else "official frozen model.reward_inference"
    )
    manifest["valid_for_training"] = False
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--split-dir", default=None)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference-buffer", type=Path, default=None,
                        help="Official TrajectoryDictBufferMultiDim replay directory for infer-only Reward-to-Z")
    parser.add_argument("--reference-samples", type=int, default=200_000)
    parser.add_argument("--reference-topk", type=int, default=0,
                        help="Infer each reference latent from its highest positive finite rewards; 0 uses all sampled rows")
    parser.add_argument("--latent-dir", type=Path, default=None,
                        help="Reuse task_z.npy files from this directory and generate fresh HDF Teacher labels")
    parser.add_argument("--speed", type=float, default=0.5)
    parser.add_argument("--goal-sigma", type=float, default=0.5)
    parser.add_argument("--motion-weight", type=float, default=0.5)
    parser.add_argument("--weighted-reward", action="store_true", help="Use official reward_wr_inference (softmax weighting)")
    parser.add_argument("--infer-only", action="store_true", help="Screen Teacher capability without generating action-label files")
    args = parser.parse_args()
    if args.reference_samples <= 0:
        parser.error("--reference-samples must be positive")
    if args.reference_topk < 0:
        parser.error("--reference-topk must be non-negative")
    if args.reference_topk > 0 and args.reference_buffer is None:
        parser.error("--reference-topk requires --reference-buffer")
    if args.reference_buffer is not None and args.latent_dir is not None:
        parser.error("--reference-buffer and --latent-dir cannot be combined")
    if args.reference_buffer is not None and not args.infer_only:
        parser.error("--reference-buffer requires --infer-only")
    if args.latent_dir is not None and args.infer_only:
        parser.error("--latent-dir generates HDF labels and cannot be combined with --infer-only")
    if args.reference_buffer is None and (args.dataset_root is None or args.split_dir is None):
        parser.error("--dataset-root and --split-dir are required without --reference-buffer")
    root = Path(args.dataset_root) if args.dataset_root is not None else None
    output = Path(args.output_dir)
    if args.reference_buffer is not None:
        buffer_resolved = args.reference_buffer.expanduser().resolve()
        output_resolved = output.resolve()
        if (buffer_resolved == output_resolved or buffer_resolved in output_resolved.parents
                or output_resolved in buffer_resolved.parents):
            parser.error("--output-dir cannot overlap the replay directory")
    if args.latent_dir is not None:
        latent_resolved = args.latent_dir.expanduser().resolve()
        output_resolved = output.resolve()
        if (latent_resolved == output_resolved or latent_resolved in output_resolved.parents
                or output_resolved in latent_resolved.parents):
            parser.error("--output-dir cannot overlap --latent-dir")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("Use a new reward-label version directory")
    if (args.reference_buffer is not None or args.latent_dir is not None) and any(output.iterdir()):
        raise FileExistsError("Use an empty output directory for replay or latent-dir inference")
    teacher = TeacherQuery.from_checkpoint(args.teacher_checkpoint, task="carry", device=args.device)
    teacher.model.cfg = teacher.model.cfg.model_copy(update={"inference_batch_size": args.batch_size})
    manifest = {"arguments": {**vars(args),
                              "reference_buffer": None if args.reference_buffer is None else str(args.reference_buffer),
                              "latent_dir": None if args.latent_dir is None else str(args.latent_dir)},
                "inference_split": "train", "labels": [], "latents": {},
                "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "teacher_weights_path": str(_teacher_weights_path(args.teacher_checkpoint)),
                "teacher_sha256": sha256(_teacher_weights_path(args.teacher_checkpoint)),
                "split_sha256": None if args.split_dir is None else sha256(Path(args.split_dir) / "split.json"),
                "reward_definition": "upright*(exp(-(goal_distance/sigma)^2)+motion_weight*motion_score[carry:bilateral_contact])",
                "upright_frame": "world marker quaternion multiplied by box_config.geom_quat_wxyz",
                "valid_for_training": not args.infer_only,
                "teacher_observation_contract": "raw physical observation; no saved FSM masks or forced policy contacts",
                "z_source": "official frozen model.reward_inference, no LOGO or Backward in deployed Student"}
    if args.reference_buffer is not None:
        manifest = infer_from_reference_buffer(teacher, args, output, manifest)
        manifest["reward_definition"] = "Task-specific official replay reward; see reward_definitions."
        manifest.pop("upright_frame", None)
        write_json(output / "progress.json", manifest)
        write_json(output / "manifest.json", manifest)
        return

    latent_dir = args.latent_dir.expanduser().resolve() if args.latent_dir is not None else None
    source_latent_manifest = latent_dir / "manifest.json" if latent_dir is not None else None
    source_latent_manifest_sha256 = (
        sha256(source_latent_manifest) if source_latent_manifest is not None and source_latent_manifest.is_file() else None
    )
    if latent_dir is not None:
        manifest["inference_split"] = "external_canonical_latents"
        manifest["reward_definition"] = "not recomputed; provenance is in the source latent manifest"
        manifest.pop("upright_frame", None)
        manifest["latent_source"] = {
            "path": str(latent_dir),
            "manifest_path": str(source_latent_manifest) if source_latent_manifest.is_file() else None,
            "manifest_sha256": source_latent_manifest_sha256,
        }
        manifest["z_source"] = "canonical task latents loaded from --latent-dir; Teacher actions queried anew"

    entries = {split: split_entries(args.split_dir, split) for split in ("train", "val", "test")}
    for task in TASKS:
        if latent_dir is not None:
            source_latent = latent_dir / f"{task}_z.npy"
            if not source_latent.is_file():
                raise FileNotFoundError(f"Missing canonical latent for {task}: {source_latent}")
            z_array = np.load(source_latent, allow_pickle=False)
            if z_array.shape != (1, 256) or z_array.dtype != np.float32 or not np.isfinite(z_array).all():
                raise ValueError(
                    f"Expected finite float32 canonical {task} latent with shape [1, 256], got {z_array.shape}/{z_array.dtype}"
                )
            z = torch.as_tensor(z_array, dtype=torch.float32, device=teacher.model.device)
            if float(z.norm()) < 1e-6:
                raise ValueError(f"{task}: source canonical latent has zero norm")
            latent_output = output / f"{task}_z.npy"
            np.save(latent_output, z.cpu().numpy())
            manifest["latents"][task] = {
                "file": latent_output.name,
                "sha256": sha256(latent_output),
                "source_path": str(source_latent),
                "source_sha256": sha256(source_latent),
                "source_manifest_sha256": source_latent_manifest_sha256,
                "norm": float(z.norm()),
            }
        else:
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
                                         "finalized": 0, "num_steps": n,
                                         "latent_source": "latent_dir" if latent_dir is not None else "reward",
                                         "latent_sha256": manifest["latents"][task]["sha256"]})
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
