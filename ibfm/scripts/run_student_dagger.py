"""Reproduce Exp01 from BC100: four cumulative, probability-mixed DAgger rounds."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess

import h5py
import numpy as np

from scripts.evaluate_student_bc import TASKS, rollout_environment, scenario_parameters


ROOT = Path(__file__).resolve().parents[1]
SCENE_SEED = 20461212
MAX_STEPS = 3000
POST_SUCCESS_STEPS = 100


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def offline_episodes(root):
    paths = sorted(root.glob("*/episode_*.h5"))
    counts = dict.fromkeys(TASKS, 0)
    frames = 0
    for path in paths:
        with h5py.File(path, "r") as episode:
            attrs = episode.attrs
            if attrs["schema_version"] != 3 or not attrs["finalized"] or attrs["num_steps"] <= 0:
                raise ValueError(f"Invalid Teacher episode: {path}")
            counts[attrs["task"]] += 1
            frames += int(attrs["num_steps"])
    if set(counts.values()) != {90} or frames != 384259:
        raise ValueError(f"Expected the BC100 dataset (90 per task, 384259 frames), got {counts}, {frames}")
    return paths


def collected_episode(directory, expected):
    paths = list((directory / "dataset").glob("*/episode_*.h5"))
    if len(paths) != 1:
        raise ValueError(f"Expected one episode in {directory}")
    path = paths[0]
    evaluation = json.loads((directory / "student_evaluation/evaluation.json").read_text())
    with h5py.File(path, "r") as episode:
        attrs = episode.attrs
        steps = int(attrs["num_steps"])
        if any(attrs[key] != value for key, value in expected.items()):
            raise ValueError(f"Different scene, action RNG or collection policy: {path}")
        if not evaluation["finalized"] or evaluation["num_steps"] != steps or evaluation["physical_reset_steps"]:
            raise ValueError(f"Incomplete or reset rollout: {path}")
        reason = attrs["termination_reason"]
        success = reason == "task_complete" and attrs["success"] and (
            attrs["post_success_steps_collected"] >= POST_SUCCESS_STEPS
        )
        timeout = reason == "max_steps" and steps == MAX_STEPS
        if not (success or timeout) or not 0 < steps <= MAX_STEPS:
            raise ValueError(f"Invalid episode ending: {path}")
        for flag, terminal in (("terminated", success), ("truncated", timeout)):
            values = episode[flag][:]
            if values.shape != (steps,) or values[:-1].any() or bool(values[-1]) != bool(terminal):
                raise ValueError(f"Invalid {flag} flags: {path}")
        for name in ("raw_action", "student_raw_action", "executed_raw_action", "current_action"):
            if episode[f"actions/{name}"].shape != (steps, 29):
                raise ValueError(f"Invalid {name}: {path}")
    return path


def collect_one(output, checkpoint, version, index, gpu):
    group, task_index = index // 90, index % 3
    task = tuple(TASKS)[task_index]
    seed = SCENE_SEED + index
    action_seed = int(np.random.SeedSequence(
        [SCENE_SEED, 0xAC710, index, task_index]
    ).generate_state(1, dtype=np.uint32)[0])
    alpha = f"{min(1.0, 0.2 + 0.8 * index / 270.0):.12g}"
    expected = {
        "task": task, "schema_version": 3, "finalized": 1, "dagger_capture": 1,
        "dagger_method": "exp01", "dagger_action_mode": "probability",
        "dagger_batch": group, "dagger_global_episode_index": index,
        "dagger_episode_seed": seed, "dagger_action_seed": action_seed,
        "dagger_alpha": float(alpha), "student_checkpoint_path": str(checkpoint),
        "policy_version": version,
    }

    # Keep group/task/index ordering stable when StudentDataset sorts absolute paths.
    case = output / "episodes" / f"group_{group + 1:02d}" / f"{task}_global_{index:04d}"
    completed = case / "completed"
    if completed.exists():
        return collected_episode(case / completed.read_text().strip(), expected)

    # A killed launcher may have left a partial H5. Never append to or train on it.
    directory = case / f"attempt_{len(list(case.glob('attempt_*'))) + 1:03d}"
    directory.mkdir(parents=True)
    scenario = scenario_parameters(task, seed, directory / "scene", dagger=True)
    (directory / "scenario.json").write_text(json.dumps(scenario, indent=2) + "\n")
    env = rollout_environment(gpu, checkpoint, directory / "launcher_output", MAX_STEPS)
    env.update(scenario)
    tag = f"dagger_{index:04d}"
    env.update({
        "SAVE_MP4": "0", "RENDER_SIZE": "480", "VIDEO_FPS": "25", "RECORD_TAG": tag,
        "UFO_COLLECT_OBJECT_STATE": "1", "UFO_DATASET_ROOT": str(directory / "dataset"),
        "UFO_POST_SUCCESS_STEPS": str(POST_SUCCESS_STEPS),
        "UFO_STUDENT_EVAL_DIR": str(directory / "student_evaluation"),
        "UFO_DAGGER_CAPTURE": "1", "UFO_DAGGER_ALPHA": alpha,
        "UFO_DAGGER_ACTION_SEED": str(action_seed), "UFO_DAGGER_BATCH": str(group),
        "UFO_DAGGER_GLOBAL_EPISODE_INDEX": str(index), "UFO_DAGGER_POLICY_VERSION": version,
    })
    log = directory / "run.log"
    print(f"[Exp01] {index + 1}/360 {task} | P(Student)={alpha} | {log}", flush=True)
    with log.open("w") as stream:
        subprocess.run(["bash", TASKS[task], tag], cwd=ROOT, env=env, check=True,
                       stdout=stream, stderr=subprocess.STDOUT)
    path = collected_episode(directory, expected)
    marker = case / "completed.tmp"
    marker.write_text(directory.name + "\n")
    marker.replace(completed)
    return path


def main():
    run_root = Path("runs/student_bc_dagger_v1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-checkpoint", type=Path, default=run_root / "student_bc_270_v1/final.pt")
    parser.add_argument("--offline-dataset", type=Path, default=Path("data/ibfm_teacher_270_episodes"))
    parser.add_argument("--output-dir", type=Path, default=run_root / "student_dagger_exp01_v1")
    parser.add_argument("--gpu", type=int, required=True, help="Physical CUDA and EGL index")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent MuJoCo launchers")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.gpu < 0 or args.workers < 1:
        parser.error("Expected a nonnegative GPU index and at least one worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from humanoidverse.train_student_dagger import train_round

    checkpoint = args.initial_checkpoint.resolve(strict=True)
    offline = args.offline_dataset.resolve(strict=True)
    output = args.output_dir.resolve()
    if output.is_relative_to(offline) or output.is_relative_to(checkpoint.parent):
        parser.error("Choose a separate DAgger output directory")
    paths = offline_episodes(offline)
    bc = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if bc["epoch"] != 100 or bc["train_config"]["action_target"] != "raw_action":
        raise ValueError("Exp01 requires a raw_action BC100 checkpoint")
    if bc["episode_paths"] != sorted(str(path.resolve()) for path in paths):
        raise ValueError("BC100 and the offline dataset must use the same 270 episodes")
    del bc
    config = {
        "method": "exp01", "initial_checkpoint": str(checkpoint),
        "initial_sha256": sha256(checkpoint), "offline_dataset": str(offline),
        "scene_seed": SCENE_SEED, "max_steps": MAX_STEPS, "post_success_steps": POST_SUCCESS_STEPS,
    }
    manifest = output / "manifest.json"
    if args.resume:
        if json.loads(manifest.read_text())["config"] != config:
            raise ValueError("Resume settings do not match the original run")
    else:
        output.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps({
            "config": config,
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        }, indent=2) + "\n")

    for group in range(4):
        version = config["initial_sha256"] if group == 0 else sha256(checkpoint)
        # Finish all 90 episodes on the same checkpoint before any optimizer update.
        pool = ThreadPoolExecutor(max_workers=args.workers)
        try:
            futures = [
                pool.submit(collect_one, output, checkpoint, version, index, args.gpu)
                for index in range(group * 90, (group + 1) * 90)
            ]
            paths.extend(future.result() for future in as_completed(futures))
        finally:
            pool.shutdown(cancel_futures=True)
        checkpoint = train_round(
            checkpoint, version, paths, output / "training", group, output / "cache"
        )
        torch.cuda.empty_cache()
        print(f"[Exp01] round {group + 1}/4 complete: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
