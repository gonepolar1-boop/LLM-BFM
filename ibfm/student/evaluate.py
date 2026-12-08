"""Evaluate an explicitly selected Student checkpoint on val or test."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from pathlib import Path

TASKS = ("push_box", "carry_box", "kick_box")
ROLLOUT_STEPS = 3000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_sha256(path: Path) -> str:
    if path.is_file():
        return sha256(path)
    model_dir = path / "model" if (path / "model" / "model.safetensors").is_file() else path
    digest = hashlib.sha256()
    for name in ("config.json", "init_kwargs.json", "model.safetensors"):
        file = model_dir / name
        if file.is_file():
            digest.update(name.encode("utf-8"))
            digest.update(bytes.fromhex(sha256(file)))
    return digest.hexdigest()


def _resolve_manifest_file(raw: str, manifest_path: Path, repo: Path, field: str) -> Path:
    supplied = Path(raw).expanduser()
    candidates = [supplied] if supplied.is_absolute() else [
        manifest_path.parent / supplied,
        repo / supplied,
        repo / "ibfm" / supplied,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve scenario {field}: {raw}")


def _scenario_records(manifest: dict, split: str) -> list[dict]:
    scenarios = manifest.get(split)
    if not isinstance(scenarios, list) or len(scenarios) != 30:
        raise ValueError(f"Scenario manifest must contain exactly 30 entries under {split!r}")
    counts = {task: 0 for task in TASKS}
    ids: set[str] = set()
    records = []
    for index, scenario in enumerate(scenarios):
        if not isinstance(scenario, dict):
            raise ValueError(f"{split}[{index}] must be an object")
        scenario_id = str(scenario.get("id", ""))
        task = scenario.get("task")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", scenario_id) or scenario_id in {".", ".."}:
            raise ValueError(f"{split}[{index}] has an invalid scenario id: {scenario_id!r}")
        if scenario_id in ids:
            raise ValueError(f"Duplicate scenario id in {split}: {scenario_id}")
        ids.add(scenario_id)
        if task not in TASKS:
            raise ValueError(f"{scenario_id} has unsupported task {task!r}")
        counts[task] += 1
        for key in ("episode_file", "initial_conditions"):
            if not scenario.get(key):
                raise ValueError(f"{scenario_id} is missing {key}")
        records.append(scenario)
    if counts != {task: 10 for task in TASKS}:
        raise ValueError(f"{split} must contain 10 episodes per task; got {counts}")
    return records


def _normalized_goal_distance(result: dict, task: str) -> tuple[float, float]:
    object_position = result.get("final_object_position")
    goal_position = result.get("goal_position")
    if not isinstance(object_position, list) or not isinstance(goal_position, list) \
            or len(object_position) != 3 or len(goal_position) != 3:
        raise ValueError("Rollout result must include 3D final_object_position and goal_position")
    delta = [float(object_position[i]) - float(goal_position[i]) for i in range(3)]
    if task == "carry_box":
        distance = math.sqrt(sum(value * value for value in delta))
        threshold = float(result["success_parameters"]["terminal_radius"])
    else:
        raw_distance = result.get("goal_distance_m")
        distance = float(raw_distance) if raw_distance is not None else math.hypot(delta[0], delta[1])
        threshold = float(result["success_parameters"]["push_success_distance"])
    if not math.isfinite(distance) or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"Invalid final goal error or success threshold for task {task}")
    return distance, distance / threshold


def _run_closed_loop_case(
    scenario: dict, case_dir: Path, *, mode: str, checkpoint: Path | None,
    teacher_checkpoint: Path, checkpoint_sha256: str | None,
    teacher_checkpoint_sha256: str, repo: Path, device: str,
) -> dict:
    log_path = case_dir / "case.log"
    result_path = case_dir / "currentrollout.json"
    command = [
        sys.executable, "-u", "-m", "student.rollout",
        "--mode", mode,
        "--z-provider", "teacher_oracle_dynamic",
        "--initialization", "official_reset",
        "--task", scenario["task"],
        "--episode-file", str(scenario["_episode_path"]),
        "--initial-conditions", str(scenario["_initial_conditions_path"]),
        "--teacher-checkpoint", str(teacher_checkpoint),
        "--steps", str(ROLLOUT_STEPS),
        "--device", device,
        "--output", str(result_path),
    ]
    if mode == "student":
        if checkpoint is None:
            raise ValueError("Student mode requires a checkpoint")
        command.extend(["--student-checkpoint", str(checkpoint)])
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=repo / "ibfm", stdout=log, stderr=subprocess.STDOUT,
        )
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(
            f"Rollout {scenario['id']} failed with exit code {return_code}; see {log_path}"
        )
    if not result_path.is_file():
        raise RuntimeError(f"Rollout {scenario['id']} produced no result; see {log_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    required = (
        "success", "ever_success", "ever_fallen", "goal_distance_m",
        "final_object_position", "goal_position", "termination_reason",
        "steps", "physics_identity", "checkpoint_sha256", "success_parameters",
    )
    missing = [key for key in required if key not in result]
    if missing:
        raise ValueError(f"Rollout {scenario['id']} result is missing fields: {missing}")
    if result.get("mode") != mode:
        raise ValueError(f"Rollout {scenario['id']} ran in unexpected mode {result.get('mode')!r}")
    result_checkpoint_hashes = result["checkpoint_sha256"]
    if result_checkpoint_hashes.get("teacher", {}).get("sha256") != teacher_checkpoint_sha256:
        raise ValueError(f"Rollout {scenario['id']} used an unexpected Teacher checkpoint")
    if mode == "student":
        student_hash = result_checkpoint_hashes.get("student", {}).get("sha256")
        if student_hash != checkpoint_sha256:
            raise ValueError(f"Rollout {scenario['id']} used an unexpected Student checkpoint")
    elif result_checkpoint_hashes.get("student") is not None:
        raise ValueError(f"Teacher rollout {scenario['id']} unexpectedly loaded a Student checkpoint")

    steps = int(result["steps"])
    termination_reason = result["termination_reason"]
    if steps < 1 or steps > ROLLOUT_STEPS:
        raise ValueError(f"Rollout {scenario['id']} has invalid step count {steps}")
    if termination_reason == "max_steps":
        if steps != ROLLOUT_STEPS:
            raise ValueError(
                f"Rollout {scenario['id']} stopped after {steps} steps but reported max_steps"
            )
        formal_horizon_completed = True
    elif termination_reason == "physics_reset":
        formal_horizon_completed = False
    else:
        raise ValueError(
            f"Rollout {scenario['id']} has unexpected termination reason {termination_reason!r}"
        )
    goal_distance, normalized_distance = _normalized_goal_distance(result, scenario["task"])
    result["scenario_id"] = scenario["id"]
    result["scenario_task"] = scenario["task"]
    result["normalized_goal_distance"] = normalized_distance
    result["formal_horizon_completed"] = formal_horizon_completed
    result["physical_termination"] = termination_reason == "physics_reset"
    result["case_directory"] = str(case_dir)
    result["case_log"] = str(log_path)
    result["summary_goal_distance_m"] = goal_distance
    return result


def evaluate_closed_loop(
    checkpoint, scenarios_path, split, output_dir, *, device, teacher_checkpoint,
    workers=3, mode="student",
) -> dict:
    """Evaluate 30 fixed scenarios with the official reset and dynamic oracle-z provider."""
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test'")
    if mode not in ("student", "teacher"):
        raise ValueError("mode must be 'student' or 'teacher'")
    if not isinstance(workers, int) or workers < 1 or workers > 3:
        raise ValueError("workers must be between 1 and 3")
    checkpoint_path = Path(checkpoint).expanduser().resolve() if checkpoint is not None else None
    teacher_path = Path(teacher_checkpoint).expanduser().resolve()
    if mode == "student" and checkpoint_path is None:
        raise ValueError("Student mode requires a checkpoint")
    if checkpoint_path is not None and not checkpoint_path.exists():
        raise FileNotFoundError(f"Student checkpoint does not exist: {checkpoint_path}")
    if not teacher_path.exists():
        raise FileNotFoundError(f"Teacher checkpoint does not exist: {teacher_path}")

    manifest_path = Path(scenarios_path).expanduser().resolve()
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Scenario manifest root must be an object")
    scenarios = _scenario_records(manifest, split)
    repo = Path(__file__).resolve().parents[2]
    prepared = []
    for scenario in scenarios:
        record = dict(scenario)
        record["_episode_path"] = _resolve_manifest_file(
            str(scenario["episode_file"]), manifest_path, repo, "episode_file",
        )
        record["_initial_conditions_path"] = _resolve_manifest_file(
            str(scenario["initial_conditions"]), manifest_path, repo, "initial_conditions",
        )
        prepared.append(record)

    checkpoint_hash = _checkpoint_sha256(checkpoint_path) if checkpoint_path is not None else None
    teacher_checkpoint_hash = _checkpoint_sha256(teacher_path)
    output_root = Path(output_dir).expanduser().resolve()
    summary_path = output_root / "summary.json"
    if summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing summary: {summary_path}")
    split_root = output_root / split
    split_root.mkdir(parents=True, exist_ok=True)
    case_dirs = {}
    for scenario in prepared:
        case_dir = split_root / str(scenario["id"])
        case_dir.mkdir(parents=False, exist_ok=False)
        case_dirs[scenario["id"]] = case_dir

    results_by_id = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_ids = {
            executor.submit(
                _run_closed_loop_case, scenario, case_dirs[str(scenario["id"])],
                mode=mode, checkpoint=checkpoint_path, teacher_checkpoint=teacher_path,
                checkpoint_sha256=checkpoint_hash,
                teacher_checkpoint_sha256=teacher_checkpoint_hash,
                repo=repo, device=str(device),
            ): str(scenario["id"])
            for scenario in prepared
        }
        failures = []
        for future in as_completed(future_ids):
            scenario_id = future_ids[future]
            try:
                results_by_id[scenario_id] = future.result()
            except Exception as error:
                failures.append((scenario_id, error))
    if failures:
        details = "; ".join(f"{scenario_id}: {error}" for scenario_id, error in failures)
        raise RuntimeError(f"Closed-loop evaluation failed: {details}") from failures[0][1]

    rollouts = [results_by_id[str(scenario["id"])] for scenario in prepared]
    per_task = {}
    for task in TASKS:
        task_rollouts = [result for result in rollouts if result["scenario_task"] == task]
        final_successes = sum(bool(result["success"]) for result in task_rollouts)
        ever_successes = sum(bool(result["ever_success"]) for result in task_rollouts)
        falls = sum(bool(result["ever_fallen"]) for result in task_rollouts)
        per_task[task] = {
            "episodes": len(task_rollouts),
            "final_successes": final_successes,
            "ever_successes": ever_successes,
            "falls": falls,
            "final_success_rate": final_successes / len(task_rollouts),
            "ever_success_rate": ever_successes / len(task_rollouts),
            "fall_rate": falls / len(task_rollouts),
            "mean_goal_distance_m": sum(
                float(result["summary_goal_distance_m"]) for result in task_rollouts
            ) / len(task_rollouts),
            "mean_normalized_goal_distance": sum(
                float(result["normalized_goal_distance"]) for result in task_rollouts
            ) / len(task_rollouts),
            "actual_completed_steps": sum(int(result["steps"]) for result in task_rollouts),
            "actual_completed_3000_episodes": sum(
                bool(result["formal_horizon_completed"]) for result in task_rollouts
            ),
        }

    summary = {
        "mode": mode,
        "split": split,
        "scenario_manifest": str(manifest_path),
        "scenario_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "scenario_seed": manifest.get("seed"),
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_role": (
            "student_policy" if mode == "student" else
            "research_reference_only" if checkpoint_path is not None else None
        ),
        "teacher_checkpoint": str(teacher_path),
        "teacher_checkpoint_sha256": teacher_checkpoint_hash,
        "device": str(device),
        "workers": workers,
        "planned_steps_per_episode": ROLLOUT_STEPS,
        "actual_completed_steps_per_task": {
            task: per_task[task]["actual_completed_steps"] for task in TASKS
        },
        "actual_completed_3000_episodes_per_task": {
            task: per_task[task]["actual_completed_3000_episodes"] for task in TASKS
        },
        "task_macro_final_success": sum(
            per_task[task]["final_success_rate"] for task in TASKS
        ) / len(TASKS),
        "task_macro_fall_rate": sum(per_task[task]["fall_rate"] for task in TASKS) / len(TASKS),
        "task_macro_normalized_goal_distance": sum(
            per_task[task]["mean_normalized_goal_distance"] for task in TASKS
        ) / len(TASKS),
        "per_task": per_task,
        "rollouts": rollouts,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with summary_path.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return summary

def command_mapping(checkpoint_args: dict, provenance: dict, use_command: bool):
    if checkpoint_args.get("episode_goal_command"):
        if checkpoint_args.get("command_json"):
            raise ValueError("Checkpoint records two command sources")
        return None
    command_path = checkpoint_args.get("command_json")
    if command_path:
        path = Path(command_path).expanduser()
        if not path.is_absolute() and not path.is_file():
            repo = Path(__file__).resolve().parents[2]
            path = next((candidate for candidate in (repo / path, repo / "ibfm" / path) if candidate.is_file()), path)
        if not path.is_file():
            raise FileNotFoundError(f"Training command JSON is unavailable: {command_path}")
        expected = provenance.get("command_sha256")
        if expected and sha256(path) != expected:
            raise ValueError("Command JSON differs from the one recorded in the checkpoint")
        return json.loads(path.read_text(encoding="utf-8"))
    if provenance.get("command_sha256"):
        raise ValueError("Checkpoint records a command JSON, but its path is missing")
    if use_command:
        return {task: [0.0, 0.0, 0.0] for task in ("push_box", "carry_box", "kick_box")}
    return None


def validate_provenance(args, checkpoint, provenance):
    train_args = provenance.get("arguments", {})
    source = provenance.get("latent_source", train_args.get("latent_source"))
    if source != "oracle":
        raise ValueError(f"Only oracle-z checkpoints are supported by this evaluator; got {source!r}")
    if train_args.get("latent_source", source) != source:
        raise ValueError("Checkpoint latent_source differs from its training arguments")
    recorded_label_root = train_args.get("label_root")
    recorded_manifest = provenance.get("label_manifest_sha256")
    if recorded_label_root or recorded_manifest:
        raise ValueError("Reward-label checkpoints are not supported by this evaluator")

    saved_config = provenance.get("model_config", {})
    saved_use_command = bool(checkpoint["model_config"].get("use_command", False))
    if saved_use_command != bool(saved_config.get("use_command", False)):
        raise ValueError("Checkpoint model command config is inconsistent")
    if saved_use_command != bool(train_args.get("use_command", False)):
        raise ValueError("Checkpoint command config differs from its training arguments")
    episode_goal_command = bool(train_args.get("episode_goal_command", False))
    if episode_goal_command and not saved_use_command:
        raise ValueError("Episode-goal command checkpoint has use_command disabled")
    if episode_goal_command and train_args.get("command_json"):
        raise ValueError("Checkpoint records two command sources")
    commands = command_mapping(train_args, provenance, saved_use_command)
    command_source = provenance.get("command_source")
    expected_source = (
        "episode_goal_from_reset_pose" if episode_goal_command else
        "external_command_json" if train_args.get("command_json") else
        "task_onehot_zero_displacement" if saved_use_command else "disabled"
    )
    if command_source is not None and command_source != expected_source:
        raise ValueError("Checkpoint command source differs from its training arguments")

    split_dir = Path(args.split_dir)
    split_files = ("split.json", "train.txt", "val.txt", "test.txt")
    current_splits = {name: sha256(split_dir / name) for name in split_files}
    if current_splits != provenance.get("split_sha256"):
        raise ValueError("Evaluation split files differ from the checkpoint provenance")

    dataset_root = Path(args.dataset_root)
    current_data = {path.relative_to(dataset_root).as_posix(): sha256(path) for path in sorted(dataset_root.glob("*/*.h5"))}
    if current_data != provenance.get("dataset_sha256"):
        raise ValueError("HDF5 dataset files differ from the checkpoint provenance")
    return source, commands, episode_goal_command

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Student checkpoint; optional research reference for Teacher baseline")
    parser.add_argument("--dataset-root", help="Offline evaluation dataset root")
    parser.add_argument("--split-dir", help="Offline evaluation split directory")
    parser.add_argument("--split", choices=("val", "test"))
    parser.add_argument("--output", help="Offline evaluation result JSON")
    parser.add_argument("--closed-loop-scenarios", type=Path, help="Run formal closed-loop scenarios from a JSON manifest")
    parser.add_argument("--output-dir", type=Path, help="New output root for closed-loop cases and summary.json")
    parser.add_argument("--teacher-checkpoint", type=Path, help="Teacher checkpoint required by the dynamic oracle-z provider")
    parser.add_argument("--mode", choices=("student", "teacher"), default="student")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent rollout processes (maximum 3)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-length", type=int, default=128)
    args = parser.parse_args()

    if args.closed_loop_scenarios is not None:
        if args.split is None or args.output_dir is None or args.teacher_checkpoint is None:
            parser.error("--closed-loop-scenarios requires --split, --output-dir, and --teacher-checkpoint")
        if args.mode == "student" and args.checkpoint is None:
            parser.error("Student closed-loop evaluation requires --checkpoint")
        summary = evaluate_closed_loop(
            args.checkpoint,
            args.closed_loop_scenarios,
            args.split,
            args.output_dir,
            device=args.device,
            teacher_checkpoint=args.teacher_checkpoint,
            workers=args.workers,
            mode=args.mode,
        )
        print(json.dumps({
            "summary": str(args.output_dir.expanduser().resolve() / "summary.json"),
            "split": summary["split"],
            "task_macro_final_success": summary["task_macro_final_success"],
            "task_macro_fall_rate": summary["task_macro_fall_rate"],
            "task_macro_normalized_goal_distance": summary["task_macro_normalized_goal_distance"],
        }, ensure_ascii=False), flush=True)
        return

    if args.checkpoint is None or args.dataset_root is None or args.split_dir is None \
            or args.split is None or args.output is None:
        parser.error("Offline evaluation requires --checkpoint, --dataset-root, --split-dir, --split, and --output")

    import numpy as np
    import torch
    from types import SimpleNamespace

    from student.dataset import StudentSequenceDataset
    from student.model import StudentActor
    from student.train_bc import run_epoch

    torch.set_num_threads(4)

    checkpoint_path = args.checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    provenance = checkpoint.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Checkpoint has no training provenance")
    device = torch.device(args.device)
    model = StudentActor.from_checkpoint(checkpoint_path, device=device)
    latent_source, commands, episode_goal_command = validate_provenance(args, checkpoint, provenance)

    dataset = StudentSequenceDataset(
        args.dataset_root, args.split_dir, args.split,
        commands_by_task=commands, episode_goal_commands=episode_goal_command,
    )
    train_args = provenance.get("arguments", {})
    eval_args = SimpleNamespace(
        batch_size=args.batch_size, chunk_length=args.chunk_length,
        seed=int(train_args.get("seed", 0)), amp=bool(train_args.get("amp", True)),
        shuffle_z=False,
    )
    metrics = run_epoch(model, dataset, eval_args, device)
    metrics["mae"] = float(np.mean(metrics["joint_mae"]))
    metrics["rmse"] = math.sqrt(metrics["mse"])
    for task_metrics in metrics["tasks"].values():
        task_metrics["mae"] = float(np.mean(task_metrics["joint_mae"]))
        task_metrics["rmse"] = math.sqrt(task_metrics["mse"])

    repo = Path(__file__).resolve().parents[2]
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    git_dirty = subprocess.check_output(["git", "status", "--short"], cwd=repo, text=True).strip()
    result = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256(checkpoint_path),
        "training_git_sha": provenance.get("git_sha"),
        "code_sha": git_sha,
        "code_dirty_status": git_dirty,
        "evaluate_script_sha256": sha256(Path(__file__)),
        "split": args.split,
        "latent_source": latent_source,
        "command_enabled": bool(model.config.use_command),
        "command_source": provenance.get("command_source", "episode_goal_from_reset_pose" if episode_goal_command else None),
        "goal_command_assumption": provenance.get("goal_command_assumption"),
        "checkpoint_selected_explicitly": True,
        "model_selection_performed": False,
        "metrics": metrics,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
