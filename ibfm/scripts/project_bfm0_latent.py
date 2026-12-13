"""Fit only BFM-Zero latents to recorded Teacher actions; never step a simulator."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoidverse.agents.fb.model import FBModel
from humanoidverse.bfm0_latent_projection import digest, load_components
from humanoidverse.utils.robot_spec import load_robot_training_spec

TASKS = ("push_box", "carry_box", "kick_box")


def match_parameter(name, parameters):
    return next(float(value) for key, value in parameters.items() if key in name)


def control_profiles(checkpoint_dir, teacher_config, profile):
    teacher = load_robot_training_spec(teacher_config)
    names = teacher.robot.control_joint_names
    source = json.loads((checkpoint_dir / "config.json").read_text())["env"]
    overrides = list(source["hydra_overrides"])
    if profile == "compat":
        overrides = [item for item in overrides if not item.startswith("robot=")]
        overrides.append("robot=g1/g1_29dof_bfm_zero")
    with hydra.initialize_config_dir(config_dir=str(ROOT / "humanoidverse/config"), version_base=None):
        cfg = hydra.compose(config_name=source["relative_config_path"], overrides=overrides)
    robot = cfg.robot
    if list(robot.dof_names) != names:
        raise ValueError("Checkpoint and Teacher joint orders differ")
    defaults_teacher = np.array([teacher.default_joint_angles[name] for name in names], np.float32)
    defaults_bfm = np.array([robot.init_state.default_joint_angles[name] for name in names], np.float32)
    teacher_scale = np.array([
        teacher.action_scale_overrides.get(name, teacher.action_scale)
        * teacher.effort_limits[i] / match_parameter(name, teacher.stiffness)
        for i, name in enumerate(names)
    ], np.float32)
    # Match the official MJLab _action_target_scale, including its rescale switch.
    bfm_scale = np.array([
        float(robot.control.action_scale)
        * (float(robot.dof_effort_limit_list[i]) / match_parameter(name, robot.control.stiffness)
           if robot.control.action_rescale else 1.0)
        for i, name in enumerate(names)
    ], np.float32)
    limits = np.array([teacher.robot.joint_ranges[name] for name in names], np.float32)
    if profile == "teacher":
        defaults_bfm, bfm_scale = defaults_teacher.copy(), teacher_scale.copy()
    return {
        "profile": profile, "joint_names": names,
        "teacher_defaults": defaults_teacher, "bfm_defaults": defaults_bfm,
        "teacher_scale": teacher_scale, "bfm_scale": bfm_scale,
        "limits": limits, "normalize_action_to": float(robot.control.normalize_action_to),
        "action_clip": float(robot.control.action_clip_value),
        "teacher_normalize_action_to": float(teacher.normalize_action_to),
        "resolved_hydra_robot": OmegaConf.to_container(robot, resolve=False),
    }


def mapped_observations(state, last_action, history, privileged, control, mode):
    state, last_action, history = state.copy(), last_action.copy(), history.copy()
    if mode == "mapped":
        delta = control["teacher_defaults"] - control["bfm_defaults"]
        state[..., :29] += delta
        history[..., 128:244] += np.tile(delta, 4)

        def convert(actions):
            # Preserve pre-joint-limit command semantics; bound commands as the BFM controller does.
            return np.clip(
                (control["teacher_defaults"] + actions * control["teacher_scale"]
                 - control["bfm_defaults"]) / control["bfm_scale"],
                -control["action_clip"], control["action_clip"],
            )

        last_action = convert(last_action)
        history[..., :116] = convert(history[..., :116].reshape(-1, 4, 29)).reshape(-1, 116)
    return {"state": state, "last_action": last_action,
            "history_actor": history, "privileged_state": privileged.copy()}


def read_samples(root, tasks, frames_per_episode, seed, sequence_length, control, action_mode):
    observations, futures, labels, records, sources = [], [], [], [], []
    for task in tasks:
        for path in sorted((root / task).glob("episode_*.h5")):
            with h5py.File(path, "r") as episode:
                if int(episode.attrs["schema_version"]) != 3 or not episode.attrs["finalized"]:
                    raise ValueError(f"Not a finalized schema-3 episode: {path}")
                length = int(episode.attrs["num_steps"])
                phases = episode["phase"][:]
                mapping = json.loads(episode.attrs["phase_mapping"])
                episode_seed = int.from_bytes(hashlib.sha256(str(path.relative_to(root)).encode()).digest()[:4], "little")
                rng = np.random.default_rng([seed, episode_seed])
                # Cover every observed phase, then sample the remaining frames across time.
                selected = {int(rng.choice(np.flatnonzero(phases == phase))) for phase in np.unique(phases)}
                selected.update(np.linspace(0, length - 1, frames_per_episode, dtype=int).tolist())
                indices = np.array(sorted(selected))
                state, privileged = episode["state"][:], episode["privileged_self"][:]
                obs = mapped_observations(
                    state[indices], episode["last_action"][:][indices], episode["history_actor"][:][indices],
                    privileged[indices], control, action_mode,
                )
                observations.append(obs)
                # Official tracking uses a mean of the next seq_length Backward embeddings.
                future_indices = np.minimum(indices[:, None] + np.arange(1, sequence_length + 1), length - 1)
                future_state = state[future_indices].copy()
                if action_mode == "mapped":
                    future_state[..., :29] += control["teacher_defaults"] - control["bfm_defaults"]
                futures.append({"state": future_state, "privileged_state": privileged[future_indices]})
                raw = episode["actions/raw_action"][:][indices]
                main_q = np.clip(
                    control["teacher_defaults"] + raw * control["teacher_normalize_action_to"] * control["teacher_scale"],
                    control["limits"][:, 0], control["limits"][:, 1],
                )
                labels.append({"raw_action": raw, "main_q_target": main_q,
                               "executed_q_target": episode["actions/q_target"][:][indices]})
                for index in indices:
                    records.append({"task": task, "episode": path.stem, "step": int(index),
                                    "phase": mapping[str(int(phases[index]))]})
                sources.append({"path": str(path), "bytes": path.stat().st_size,
                                "mtime_ns": path.stat().st_mtime_ns, "num_steps": length})
    obs = {key: np.concatenate([item[key] for item in observations]) for key in observations[0]}
    future = {key: np.concatenate([item[key] for item in futures]) for key in futures[0]}
    target = {key: np.concatenate([item[key] for item in labels]) for key in labels[0]}
    return obs, future, target, records, sources


def fit_latents(actor, observation, starts, target, predict, project, args, batch_id):
    count, restarts, dim = starts.shape
    expanded_obs = {key: value.repeat_interleave(restarts, dim=0) for key, value in observation.items()}
    expanded_target = target.repeat_interleave(restarts, dim=0)
    z = torch.nn.Parameter(starts.reshape(-1, dim).clone())
    optimizer = torch.optim.Adam([z], lr=args.lr)
    best_loss = torch.full((count * restarts,), float("inf"), device=z.device)
    best_z = z.detach().clone()
    curve = []
    for step in range(args.iterations + 1):
        step_started = time.perf_counter()
        action = actor(expanded_obs, project(z), args.actor_std).mean
        error = (predict(action) - expanded_target).square().mean(-1)
        with torch.no_grad():
            improved = error < best_loss
            best_loss[improved] = error[improved]
            best_z[improved] = project(z.detach())[improved]
        if step % 50 == 0 or step == args.iterations:
            value = best_loss.reshape(count, restarts).min(-1).values.mean().item()
            curve.append({"batch": batch_id, "iteration": step, "best_mse": value})
            print(f"[bfm0lp] batch={batch_id} iteration={step} best_mse={value:.8g}", flush=True)
        if step == args.iterations:
            break
        optimizer.zero_grad(set_to_none=True)
        error.mean().backward()
        optimizer.step()
        optimizer.param_groups[0]["lr"] = args.lr * (0.05 + 0.95 * (1 + math.cos(math.pi * (step + 1) / args.iterations)) / 2)
        if args.device == "cuda" and args.gpu_duty_cycle < 1:
            torch.cuda.synchronize()
            time.sleep((time.perf_counter() - step_started) * (1 / args.gpu_duty_cycle - 1))
    choice = best_loss.reshape(count, restarts).argmin(-1)
    return best_z.reshape(count, restarts, dim)[torch.arange(count, device=z.device), choice], curve


def refine_latents(actor, observation, latent, target, predict, project, args):
    """Damped least-squares on the sphere tangent; keep the best feasible candidate."""
    solutions, diagnostics = [], []
    for index, initial in enumerate(latent):
        current = initial.detach().clone()
        obs = {key: value[index:index + 1] for key, value in observation.items()}

        def output(z):
            return predict(actor(obs, project(z[None]), args.actor_std).mean)[0]

        start_mse = float((output(current) - target[index]).square().mean().detach())
        reason = "max_steps"
        for step in range(args.dls_steps):
            step_started = time.perf_counter()
            jacobian = torch.autograd.functional.jacobian(output, current, vectorize=True)
            with torch.no_grad():
                residual = target[index] - output(current)
                if residual.square().mean() < 1e-10:
                    reason = "tolerance"
                    break
                gram = jacobian @ jacobian.T
                damping = 1e-4 * gram.diag().mean() + 1e-8
                delta = jacobian.T @ torch.linalg.solve(
                    gram + damping * torch.eye(gram.shape[0], device=gram.device), residual,
                )
                delta *= min(1.0, 3.0 / max(float(delta.norm()), 1e-12))
                factors = torch.tensor([0.0, 0.0625, 0.125, 0.25, 0.5, 1.0], device=current.device)
                candidates = project(current[None] + factors[:, None] * delta)
                expanded = {key: value.expand(len(factors), -1) for key, value in obs.items()}
                errors = (predict(actor(expanded, candidates, args.actor_std).mean) - target[index]).square().mean(-1)
                choice = int(errors.argmin())
                current = candidates[choice]
            if args.device == "cuda" and args.gpu_duty_cycle < 1:
                torch.cuda.synchronize()
                time.sleep((time.perf_counter() - step_started) * (1 / args.gpu_duty_cycle - 1))
            if choice == 0:
                reason = "line_search_stationary"
                break
        solutions.append(current)
        diagnostics.append({"sample_in_batch": index, "steps": step + 1, "stop_reason": reason,
                            "start_mse": start_mse,
                            "end_mse": float((output(current) - target[index]).square().mean().detach())})
        if (index + 1) % 32 == 0:
            print(f"[bfm0lp] DLS completed {index + 1}/{len(latent)} samples", flush=True)
    return torch.stack(solutions), diagnostics


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def control_bounds(args, tasks):
    """An analytic necessary bound, independent of latent optimization or network weights."""
    results = {}
    for profile in ("teacher", "checkpoint", "compat"):
        control = control_profiles(args.model_dir.parents[1], args.teacher_robot_config, profile)
        defaults, scale, limits = control["bfm_defaults"], control["bfm_scale"], control["limits"]
        lower = np.clip(defaults - control["normalize_action_to"] * scale, limits[:, 0], limits[:, 1])
        upper = np.clip(defaults + control["normalize_action_to"] * scale, limits[:, 0], limits[:, 1])
        results[profile] = {"control": control, "q_lower": lower, "q_upper": upper, "tasks": {}}
        for task in tasks:
            targets = {"main": [], "executed": []}
            for path in sorted((args.dataset_root / task).glob("episode_*.h5")):
                with h5py.File(path, "r") as episode:
                    if not episode.attrs["finalized"] or int(episode.attrs["schema_version"]) != 3:
                        raise ValueError(f"Not a finalized schema-3 episode: {path}")
                    raw = episode["actions/raw_action"][:]
                    targets["main"].append(np.clip(
                        control["teacher_defaults"] + raw * control["teacher_normalize_action_to"] * control["teacher_scale"],
                        limits[:, 0], limits[:, 1],
                    ))
                    targets["executed"].append(episode["actions/q_target"][:])
            results[profile]["tasks"][task] = {}
            for name, arrays in targets.items():
                target = np.concatenate(arrays)
                error = target - np.clip(target, lower, upper)
                results[profile]["tasks"][task][name] = {
                    "episodes": len(arrays), "frames": len(target),
                    "unreachable_frame_fraction": float(np.mean(np.max(np.abs(error), axis=-1) > 1e-5)),
                    "floor_mae_rad": float(np.abs(error).mean()),
                    "floor_rmse_rad": float(np.sqrt(np.square(error).mean())),
                    "per_joint_floor_mae_rad": np.abs(error).mean(0),
                    "per_joint_unreachable_fraction": (np.abs(error) > 1e-5).mean(0),
                }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="BFM-Zero checkpoint/model directory")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-robot-config", type=Path, default=ROOT / "configs/robots/g1_29dof.yaml")
    parser.add_argument("--profile", choices=("teacher", "checkpoint", "compat"), default="teacher")
    parser.add_argument("--target", choices=("raw", "main", "executed", "self"), default="raw")
    parser.add_argument("--action-history", choices=("recorded", "mapped"), default="recorded")
    parser.add_argument("--task", choices=("all", *TASKS), default="all")
    parser.add_argument("--frames-per-episode", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--random-starts", type=int, default=2)
    parser.add_argument("--dls-steps", type=int, default=0)
    parser.add_argument("--initial-latents", type=Path, help="Resume from a saved NPZ with exactly the same sampled observations")
    parser.add_argument("--bounds-only", action="store_true", help="Check all recorded joint targets against control ranges without loading weights")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gpu-duty-cycle", type=float, default=0.1, help="CUDA work / work+sleep; reserve resources for other jobs")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=4728)
    args = parser.parse_args()
    if not 0 < args.gpu_duty_cycle <= 1:
        parser.error("--gpu-duty-cycle must be in (0, 1]")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    tasks = TASKS if args.task == "all" else (args.task,)
    if args.bounds_only:
        results = control_bounds(args, tasks)
        (args.output_dir / "bfm0lp_control_bounds.json").write_text(json.dumps(
            {"results": results, "dataset_root": str(args.dataset_root),
             "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
             "checkpoint_profile_note": "current main Hydra resolution; historical resolved training PD was not saved"},
            indent=2, default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value),
        ))
        return
    config, (actor, backward, normalizer) = load_components(args.model_dir, args.device)
    args.actor_std = config.actor_std
    holder = SimpleNamespace(cfg=config)
    project = lambda z: FBModel.project_z(holder, z)
    control = control_profiles(args.model_dir.parents[1], args.teacher_robot_config, args.profile)
    obs, future, labels, records, sources = read_samples(
        args.dataset_root, tasks, args.frames_per_episode, args.seed, config.seq_length, control, args.action_history,
    )
    initial_z = None
    if args.initial_latents is not None:
        with np.load(args.initial_latents) as previous:
            if any(not np.array_equal(previous["obs_" + key], value) for key, value in obs.items()):
                raise ValueError("Saved latents do not match the current sampled observations")
            initial_z = previous["z"].copy()
    frozen_before = digest((actor, backward, normalizer))
    tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device=args.device)
    defaults, scale, limits = tensor(control["bfm_defaults"]), tensor(control["bfm_scale"]), tensor(control["limits"])
    raw_to_q = lambda action: defaults + action * control["normalize_action_to"] * scale
    physical_q = lambda action: raw_to_q(action).clamp(limits[:, 0], limits[:, 1])
    target = tensor(labels["raw_action" if args.target in ("raw", "self") else args.target + "_q_target"])
    def physical_fit(action):
        unclipped = raw_to_q(action)
        # Forward is the actual executed joint target. A straight-through controller
        # clamp gradient lets z escape an initially wrong saturated joint limit.
        return unclipped + (physical_q(action) - unclipped).detach()

    predict = (lambda action: action) if args.target in ("raw", "self") else physical_fit
    source_z = None
    if args.target == "self":
        generator = torch.Generator().manual_seed(args.seed + 7919)
        source_z = project(torch.randn(len(records), config.archi.z_dim, generator=generator))
        labels["recorded_teacher_raw_action"] = labels["raw_action"].copy()
    predictions = {name: [] for name in ("backward", "tracking", "random", "optimized")}
    if args.dls_steps:
        predictions["adam_dls"] = []
    fitted_z, adam_z, curves, dls_diagnostics = [], [], [], []
    batch_size = args.batch_size
    for batch_id, start in enumerate(range(0, len(records), batch_size)):
        end = min(start + batch_size, len(records))
        with torch.no_grad():
            current = normalizer({key: tensor(value[start:end]) for key, value in obs.items()})
            z_backward = project(backward(current))
            ref = normalizer({key: tensor(value[start:end].reshape(-1, value.shape[-1])) for key, value in future.items()})
            z_tracking = project(backward(ref).reshape(end - start, config.seq_length, -1).mean(1))
            random = project(torch.randn(end - start, args.random_starts, config.archi.z_dim, device=args.device))
            starts = torch.cat((z_backward[:, None], z_tracking[:, None], random), dim=1)
            if initial_z is not None:
                starts = torch.cat((tensor(initial_z[start:end])[:, None], starts), dim=1)
            for name, latent in (("backward", z_backward), ("tracking", z_tracking), ("random", random[:, 0])):
                predictions[name].append(actor(current, latent, config.actor_std).mean.cpu().numpy())
            if source_z is not None:
                target[start:end] = actor(current, source_z[start:end].to(args.device), config.actor_std).mean
                labels["raw_action"][start:end] = target[start:end].cpu().numpy()
                labels["main_q_target"][start:end] = physical_q(target[start:end]).cpu().numpy()
        latent, curve = fit_latents(actor, current, starts, target[start:end], predict, project, args, batch_id)
        with torch.no_grad():
            predictions["optimized"].append(actor(current, latent, config.actor_std).mean.cpu().numpy())
        adam_z.append(latent.cpu().numpy())
        if args.dls_steps:
            refine_predict = predict if args.target in ("raw", "self") else physical_q
            latent, diagnostics = refine_latents(actor, current, latent, target[start:end], refine_predict, project, args)
            dls_diagnostics.extend({**row, "batch": batch_id, "sample": start + row["sample_in_batch"]} for row in diagnostics)
            with torch.no_grad():
                predictions["adam_dls"].append(actor(current, latent, config.actor_std).mean.cpu().numpy())
        fitted_z.append(latent.cpu().numpy())
        curves.extend(curve)
    predictions = {name: np.concatenate(value) for name, value in predictions.items()}
    results, sample_rows = [], []
    indices_by_group = {"all": np.arange(len(records))}
    indices_by_group.update({task: np.array([i for i, row in enumerate(records) if row["task"] == task]) for task in tasks})
    for task, phase in sorted({(row["task"], row["phase"]) for row in records}):
        indices_by_group[f"{task}/{phase}"] = np.array([
            i for i, row in enumerate(records) if row["task"] == task and row["phase"] == phase
        ])
    for name, action in predictions.items():
        q = physical_q(tensor(action)).cpu().numpy()
        residual = action - labels["raw_action"]
        q_residual = q - labels["main_q_target" if args.target != "executed" else "executed_q_target"]
        for group, indices in indices_by_group.items():
            for domain, error in (("raw_action", residual), ("q_target_rad", q_residual)):
                rows = error[indices]
                frame_mae = np.abs(rows).mean(-1)
                results.append({"method": name, "task": group, "domain": domain, "samples": len(indices),
                                "mae": float(np.abs(rows).mean()), "rmse": float(np.sqrt(np.square(rows).mean())),
                                "p95_frame_mae": float(np.quantile(frame_mae, 0.95)),
                                "fraction_frame_mae_below_0p02": float(np.mean(frame_mae < 0.02)),
                                "fraction_all_joints_below_0p05": float(np.mean(np.abs(rows).max(-1) < 0.05)),
                                "per_joint_mae": np.abs(rows).mean(0).tolist()})
        for i, row in enumerate(records):
            sample_rows.append({**row, "method": name, "raw_mae": float(np.abs(residual[i]).mean()),
                                "q_target_mae_rad": float(np.abs(q_residual[i]).mean()),
                                "q_target_max_error_rad": float(np.abs(q_residual[i]).max())})
    q_low = physical_q(-torch.ones(1, 29, device=args.device)).cpu().numpy()[0]
    q_high = physical_q(torch.ones(1, 29, device=args.device)).cpu().numpy()[0]
    reference_q = labels["executed_q_target" if args.target == "executed" else "main_q_target"]
    floor_error = reference_q - np.clip(reference_q, q_low, q_high)
    frozen_after = digest((actor, backward, normalizer))
    if frozen_before != frozen_after:
        raise RuntimeError("Frozen checkpoint components changed")
    metadata = {
        "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "component_sha256_before": frozen_before, "component_sha256_after": frozen_after,
        "source_file_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_dir": str(args.model_dir), "code_root": str(ROOT), "torch": torch.__version__,
        "model_config": config.model_dump(),
        "z_radius": math.sqrt(config.archi.z_dim) if config.archi.norm_z else None,
        "saved_z_method": "adam_dls" if args.dls_steps else "optimized",
        "initial_latents_sha256": hashlib.sha256(args.initial_latents.read_bytes()).hexdigest() if args.initial_latents else None,
        "samples": len(records), "episodes": len(sources), "sources": sources,
        "control": control, "seconds": time.perf_counter() - started,
        "scope": "offline independent-frame fit; no simulation, task success or temporal latent consistency claim",
        "tracking_baseline": "Backward mean of next seq_length recorded Teacher states; not a simulated tracking rollout",
        "sampling": "fixed time grid plus one seeded frame per phase per episode; not population-frequency weighting",
        "physical_fit_loss": "actual clipped q_target MSE; straight-through gradient at controller joint limits",
        "self_control": "independent known BFM-Zero latents generate feasible target actions at the same normalized observations" if args.target == "self" else None,
        "action_history_mapping": "pre-joint-limit affine target mapping followed by BFM action clipping" if args.action_history == "mapped" else "recorded Teacher action coordinates",
        "box_bound_floor_mae_rad": float(np.abs(floor_error).mean()),
        "unreachable_frame_fraction": float(np.mean(np.max(np.abs(floor_error), axis=-1) > 1e-5)),
        "results": results,
    }
    serialize = lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value)
    (args.output_dir / "bfm0lp_results.json").write_text(json.dumps(metadata, indent=2, default=serialize))
    write_csv(args.output_dir / "bfm0lp_samples.csv", sample_rows)
    write_csv(args.output_dir / "bfm0lp_optimization.csv", curves)
    if dls_diagnostics:
        write_csv(args.output_dir / "bfm0lp_dls.csv", dls_diagnostics)
    np.savez_compressed(args.output_dir / "bfm0lp_latents_and_actions.npz",
                        z=np.concatenate(fitted_z), z_optimized=np.concatenate(adam_z),
                        **{f"action_{key}": value for key, value in predictions.items()},
                        **({"known_source_z": source_z.numpy()} if source_z is not None else {}),
                        **labels, **{f"obs_{key}": value for key, value in obs.items()})
    print(json.dumps({key: metadata[key] for key in ("samples", "episodes", "seconds", "box_bound_floor_mae_rad", "unreachable_frame_fraction")}))
    for row in results:
        if row["method"] in ("optimized", "adam_dls") and "/" not in row["task"]:
            print({key: value for key, value in row.items() if key != "per_joint_mae"}, flush=True)


if __name__ == "__main__":
    main()
