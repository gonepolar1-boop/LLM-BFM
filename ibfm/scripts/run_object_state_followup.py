#!/usr/bin/env python3
"""Frozen I-BFM: paired data-aggregation, geometry and control-supervision experiments."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import h5py

from collect_object_state import TASKS, _environment, _next_episode_index, _saved_episodes

ROOT = Path(__file__).resolve().parents[1]
PYTHON = str(ROOT / ".venv/bin/python")
BASE_OPTIONS = [
    "--hidden-dim", "256", "--depth-encoder-type", "residual",
    "--fusion-type", "gated", "--fk-features", "--depth-validity",
    "--ema-decay", "0.995", "--scheduler", "plateau",
    "--scheduler-patience", "8", "--min-lr", "3e-6",
    "--patience", "30", "--min-epochs", "80",
    "--convergence-window", "15", "--convergence-tolerance", "0.02",
    "--seed", "4728",
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run(command, log, env=None):
    print("[followup]", " ".join(map(str, command)), flush=True)
    with log.open("a") as stream:
        subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def train(method, output, initial, extra_roots=(), options=()):
    work = output / method
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary_path = work / "training_summary.json"
        # A cap is not convergence. The parent stops explicitly if stability is not reached.
        for limit in (400, 800):
            summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
            if summary.get("converged"):
                return work / "checkpoint/best.pt"
            if summary.get("last_epoch", 0) >= limit:
                continue
            command = [
                PYTHON, "-u", "-m", "humanoidverse.train_state_estimator",
                "--work-dir", str(work), "--epochs", str(limit), *BASE_OPTIONS, *options,
            ]
            for root in extra_roots:
                command.extend(("--extra-train-root", str(root)))
            command.extend(("--resume",) if (work / "checkpoint/latest.pt").exists()
                           else ("--initialize-from", str(initial)))
            run(command, output / f"{method}.log", env={**os.environ, "CUDA_VISIBLE_DEVICES": "0",
                                                      "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
            if json.loads(summary_path.read_text()).get("converged"):
                return work / "checkpoint/best.pt"
        raise RuntimeError(f"{method} has not reached stable convergence; inspect its loss curves.")


def collect(round_index, output, checkpoint, episodes, max_steps):
    root = ROOT / f"data/object_state_g3_aggregate_20261207/round_{round_index}"
    probability = {1: 0.7, 2: 0.3}[round_index]
    root.mkdir(parents=True, exist_ok=True)
    collection_lock = (root / ".collection.lock").open("a")
    fcntl.flock(collection_lock, fcntl.LOCK_EX)
    code_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    for task_index, task in enumerate(TASKS):
        task_root = root / task
        task_root.mkdir(parents=True, exist_ok=True)
        while _saved_episodes(task_root, max_steps) < episodes:
            index = _next_episode_index(task_root)
            trial = output / "collection" / f"round_{round_index}" / task / f"episode_{index:06d}"
            trial.mkdir(parents=True, exist_ok=True)
            seed_index = {1: 10000, 2: 11000}[round_index] + task_index * 100 + index
            env = _environment(task, seed_index, root, max_steps, 100)
            env.update(
                UFO_EVAL_RESULT=str(trial / "evaluation.json"),
                UFO_STATE_ESTIMATOR=str(checkpoint), UFO_ESTIMATOR_SCOPE="full",
                UFO_OBJECT_TEACHER_PROB=str(probability),
                UFO_EXPERIMENT_MANIFEST=str(output / "manifest.json"), UFO_EXPERIMENT_COMMIT=code_commit,
                UFO_EVAL_POST_SUCCESS_STEPS="100", UFO_Z3D_RANDOM_HEIGHT_RESET="0",
                SAVE_MP4="0", VIEWER="0", HEADLESS="1",
                MUJOCO_GL="egl", MUJOCO_GL_BACKEND="egl",
                UFO_PUSH_DEVICE="cpu", UFO_CARRY_DEVICE="cpu",
                UFO_PUSH_CUDA_VISIBLE_DEVICES="", GPU_ID="",
                OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                OUTPUT_ROOT=str(trial), OUTPUT_DIR=str(trial), RECORD_TAG="rollout",
                SCENE_DIR=str(trial / "scene"),
            )
            count = _saved_episodes(task_root, max_steps)
            command = ["bash", str(ROOT / TASKS[task])]
            if task != "carry_box":
                command.append("rollout")
            run(command, trial / "launcher.log", env)
            if _saved_episodes(task_root, max_steps) <= count:
                raise RuntimeError(f"{task} produced no valid episode in {trial}")
    records = []
    for path in sorted(root.glob("*/*.h5")):
        with h5py.File(path, "r") as episode:
            if not int(episode.attrs["finalized"]):
                continue
            records.append({
                "path": str(path), "sha256": sha256(path),
                "task": str(episode.attrs["task"]), "episode_id": str(episode.attrs["episode_id"]),
                "seed": int(episode.attrs["seed"]), "num_steps": int(episode.attrs["num_steps"]),
                "estimator_sha256": str(episode.attrs["collection_estimator_sha256"]),
                "code_commit": str(episode.attrs["collection_code_commit"]),
                "teacher_probability": float(episode.attrs["collection_teacher_probability"]),
            })
    save_json(root / "collection_manifest.json", {"episodes": records, "round": round_index})
    collection_lock.close()
    return root


def offline_metrics(output, method, checkpoint, split):
    result = output / method / f"{split}_metrics.json"
    if result.exists():
        return
    run([
        PYTHON, "-u", "-m", "humanoidverse.train_state_estimator",
        "--work-dir", str(output / method), "--initialize-from", str(checkpoint),
        "--evaluate-only", "--evaluation-split", split, "--evaluation-output", str(result),
        *BASE_OPTIONS,
    ], output / f"{method}_offline.log", env={**os.environ, "CUDA_VISIBLE_DEVICES": "0",
                                            "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})


def comparison(output, checkpoints, stem="comparison"):
    summaries = json.loads((output / "closed_loop/summary.json").read_text())
    metric_names = (
        "frames", "position_mae_m", "position_rmse_m", "rotation_geodesic_deg",
        "linear_velocity_mae_m_s", "linear_velocity_rmse_m_s",
        "angular_velocity_mae_rad_s", "angular_velocity_rmse_rad_s",
        "contact_micro_f1", "contact_bilateral_f1", "visibility_f1",
    )
    rows = []
    for method in checkpoints:
        for split in ("val", "test"):
            saved = json.loads((output / method / f"{split}_metrics.json").read_text())
            metrics = saved["metrics"]
            for task in ("overall", *TASKS):
                row = {"method": method, "split": split, "task": task,
                       "checkpoint_epoch": saved["checkpoint_epoch"],
                       **{key: metrics[f"{task}/all/{key}"] for key in metric_names},
                       "visible_position_rmse_m": metrics[f"{task}/visible/position_rmse_m"],
                       "invisible_position_rmse_m": metrics[f"{task}/invisible/position_rmse_m"]}
                selected = [item for item in summaries if item["method"] == method
                            and (task == "overall" or item["task"] == task)]
                successes = sum(item["sustained_successes"] for item in selected)
                trials = sum(item["valid_trials"] for item in selected)
                row.update(full_successes=successes, full_valid_trials=trials,
                           full_success_rate=successes / trials if trials else None)
                rows.append(row)
    save_json(output / f"{stem}.json", {"offline_and_full": rows, "full_task_groups": summaries})
    with (output / f"{stem}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/object_state_followup_20261207")
    parser.add_argument("--aggregate-episodes", type=int, default=6)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=3000)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    state_path = output / "progress.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    manifest.update(
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        final_episodes_per_task=args.episodes, max_control_steps=args.max_steps,
        aggregate_episodes_per_task_per_round=args.aggregate_episodes,
        status="running",
    )
    # Keep the collection launcher utility alongside the run manifest.
    snapshot = output / "source_snapshot/scripts"
    snapshot.mkdir(parents=True, exist_ok=True)
    utility = ROOT / "scripts/collect_object_state.py"
    shutil.copy2(utility, snapshot / utility.name)
    manifest["collection_utility_sha256"] = sha256(utility)
    save_json(manifest_path, manifest)
    anchor = output / "anchor/checkpoint/best.pt"
    started = time.monotonic()

    def stage(name):
        state.update(stage=name, updated_unix=time.time(), elapsed_seconds=time.monotonic() - started)
        save_json(state_path, state)
        print(f"[followup] stage={name}", flush=True)

    try:
        stage("replay_anchor_training")
        replay = train("replay_anchor", output, anchor)
        stage("closed_loop_collection_round_1")
        round1 = collect(1, output, anchor, args.aggregate_episodes, args.max_steps)
        stage("aggregate_round_1_training")
        aggregate1 = train("aggregate_round_1", output, anchor, (round1,))
        stage("closed_loop_collection_round_2")
        round2 = collect(2, output, aggregate1, args.aggregate_episodes, args.max_steps)
        stage("aggregate_training")
        aggregate = train("aggregate", output, aggregate1, (round1, round2))
        stage("geometry_training")
        geometry = train("geometry", output, anchor, options=("--geometry-measurement",))
        stage("control_training")
        control = train("control", output, anchor,
                        options=("--control-loss-weight", "0.1", "--control-geometry-weight", "0.1",
                                 "--control-samples", "32"))
        checkpoints = {"anchor": anchor, "replay_anchor": replay, "aggregate": aggregate,
                       "geometry": geometry, "control": control}
        from run_object_state_experiments import plot_training
        plot_training(output, {}, methods=("replay_anchor", "aggregate_round_1", "aggregate", "geometry", "control"))
        stage("offline_validation")
        for method, checkpoint in checkpoints.items():
            offline_metrics(output, method, checkpoint, "val")
        # Configuration/checkpoints are now fixed. Test is run once, after all selection.
        stage("offline_locked_test")
        for method, checkpoint in checkpoints.items():
            offline_metrics(output, method, checkpoint, "test")
        stage("paired_full_closed_loop")
        run([
            PYTHON, "-u", "scripts/evaluate_object_state.py", "--scope", "full",
            "--checkpoint", "oracle", *map(str, checkpoints.values()),
            "--episodes", str(args.episodes), "--max-steps", str(args.max_steps),
            "--seed-offset", "2000", "--workers", "6", "--output-dir", str(output / "closed_loop"),
        ], output / "evaluation_full.log",
            env={**os.environ, "UFO_EXPERIMENT_MANIFEST": str(manifest_path),
                 "UFO_OBJECT_TEACHER_PROB": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        stage("comparison_tables")
        comparison(output, checkpoints)
        stage("checking_frozen_policy")
        for path, expected in manifest["frozen_policy_files_sha256"].items():
            if sha256(path) != expected:
                raise RuntimeError(f"Frozen I-BFM file changed: {path}")
        manifest = json.loads(manifest_path.read_text())
        manifest.update(status="complete", checkpoint_sha256={name: sha256(p) for name, p in checkpoints.items()})
        save_json(manifest_path, manifest)
        stage("complete")
    except Exception as error:
        state.update(stage="error", error=str(error), updated_unix=time.time())
        save_json(state_path, state)
        manifest = json.loads(manifest_path.read_text())
        manifest.update(status="error", error=str(error))
        save_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
