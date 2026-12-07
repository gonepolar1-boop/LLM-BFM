#!/usr/bin/env python3
"""Paired object-context substitution trials through the three original launchers."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from collect_object_state import REPO_ROOT, TASKS, _environment


def evaluate(checkpoint, scope, task, episode, output_root, max_steps, seed_offset, device="cpu"):
    method = "oracle" if checkpoint == "oracle" else Path(checkpoint).resolve().parents[1].name
    scope = "oracle" if checkpoint == "oracle" else scope
    trial = output_root / method / scope / task / f"episode_{episode:03d}"
    result_path = trial / "evaluation.json"
    if result_path.exists():
        cached = json.loads(result_path.read_text())
        if cached.get("status") == "complete":
            return cached
    trial.mkdir(parents=True, exist_ok=True)
    index = seed_offset + episode
    env = _environment(task, index, trial, max_steps, 100)
    env.update(
        UFO_COLLECT_OBJECT_STATE="0", UFO_OBJECT_TEACHER_PROB="0",
        UFO_EVAL_RESULT=str(result_path),
        UFO_STATE_ESTIMATOR="" if checkpoint == "oracle" else str(Path(checkpoint).resolve()),
        UFO_ESTIMATOR_SCOPE=scope, UFO_EVAL_POST_SUCCESS_STEPS="100",
        UFO_Z3D_RANDOM_HEIGHT_RESET="0",
        OUTPUT_ROOT=str(trial), OUTPUT_DIR=str(trial), RECORD_TAG="rollout",
        SAVE_MP4="0", VIEWER="0", HEADLESS="1", MUJOCO_GL="egl",
        MUJOCO_GL_BACKEND="egl", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    env.update(
        UFO_PUSH_DEVICE=device, UFO_PUSH_CUDA_VISIBLE_DEVICES="0" if device.startswith("cuda") else "",
        UFO_CARRY_DEVICE=device, GPU_ID="0" if device.startswith("cuda") else "",
    )
    # Camera/geometry and controller parameters are identical for paired seeds.
    launcher = ["bash", str(REPO_ROOT / TASKS[task])]
    if task != "carry_box":
        launcher.append("rollout")
    print(f"[evaluation] {method}/{scope}/{task} episode={episode} seed={env['SCENE_SEED']}", flush=True)
    started = time.monotonic()
    with (trial / "launcher.log").open("w") as log:
        result = subprocess.run(launcher, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode or not result_path.exists():
        failure = {
            "method": method, "scope": scope, "task": task, "episode": episode,
            "status": "runtime_error", "returncode": result.returncode,
            "log": str(trial / "launcher.log"),
        }
        (trial / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        return failure
    result = json.loads(result_path.read_text())
    result.update(
        method=method, episode=episode, status="complete", wall_seconds=time.monotonic() - started,
        max_control_steps=max_steps, policy_device=device,
        sampling_environment={name: env[name] for name in (
            "SCENE_SEED", "HEIGHT_SEED", "INITIAL_DISTANCE", "GOAL_OFFSET_X", "GOAL_OFFSET_Y",
            "ROBOT_BOX_DISTANCE_MIN", "ROBOT_BOX_DISTANCE_MAX", "TARGET_HEIGHT",
        ) if name in env},
    )
    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(result_path)
    failure_path = trial / "failure.json"
    if failure_path.exists():
        failure_path.replace(trial / "resolved_failure.json")
    return result


def summarize(rows, output_root):
    saved = {}
    for path in output_root.glob("*/*/*/episode_*/evaluation.json"):
        try:
            value = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue  # Another runner has not finalized this episode yet.
        if value.get("status") == "complete":
            saved[(value["method"], value["scope"], value["task"], value["episode"])] = value
    for value in rows:
        key = (value["method"], value["scope"], value["task"], value["episode"])
        if key not in saved or value["status"] == "complete":
            saved[key] = value
    rows = list(saved.values())
    summary = []
    for method, scope, task in sorted({(r["method"], r["scope"], r["task"]) for r in rows}):
        selected = [r for r in rows if (r["method"], r["scope"], r["task"]) == (method, scope, task)]
        valid = [r for r in selected if r["status"] == "complete"]
        successes = sum(r["post_success_complete"] for r in valid)
        n = len(valid)
        # Wilson 95% interval; failed processes are reported, never converted to successful trials.
        if n:
            p, z = successes / n, 1.96
            denominator = 1 + z*z/n
            center = (p + z*z/(2*n)) / denominator
            margin = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
            interval = [float(center - margin), float(center + margin)]
        else:
            interval = None
        summary.append({
            "method": method, "scope": scope, "task": task,
            "trials": len(selected), "valid_trials": n, "runtime_errors": len(selected) - n,
            "sustained_successes": successes, "success_rate_valid": successes / n if n else None,
            "success_rate_all_requested": successes / len(selected),
            "wilson95": interval,
            "mean_steps": float(np.mean([r["steps"] for r in valid])) if n else None,
            "action_mae": float(np.mean([r["same_z_counterfactual_action_mae"] for r in valid if r["same_z_counterfactual_action_mae"] is not None])) if any(r.get("same_z_counterfactual_action_mae") is not None for r in valid) else None,
        })
    oracle = {(r["task"], r["episode"]): r for r in rows if r["method"] == "oracle" and r["status"] == "complete"}
    for group in summary:
        paired = [(r, oracle[(r["task"], r["episode"])]) for r in rows
                  if (r["method"], r["scope"], r["task"]) == (group["method"], group["scope"], group["task"])
                  and r["status"] == "complete" and (r["task"], r["episode"]) in oracle]
        if paired:
            model_only = sum(r["post_success_complete"] and not b["post_success_complete"] for r, b in paired)
            oracle_only = sum(b["post_success_complete"] and not r["post_success_complete"] for r, b in paired)
            group.update(paired_trials=len(paired), estimator_only_successes=model_only, oracle_only_successes=oracle_only,
                         paired_success_difference_pp=100.0 * (model_only - oracle_only) / len(paired))
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", nargs="+", default=["oracle"])
    parser.add_argument("--scope", choices=("policy", "full"), default="full")
    parser.add_argument("--task", choices=(*TASKS, "all"), default="all")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--seed-offset", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1, help="Independent trial processes; Carry scene directories remain per trial.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/object_state_experiments/closed_loop"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scope_lock = (output / f"{args.scope}.lock").open("a")
    fcntl.flock(scope_lock, fcntl.LOCK_EX)
    rows = []
    jobs = [(checkpoint, task, episode) for checkpoint in args.checkpoint
            for task in (TASKS if args.task == "all" else (args.task,))
            for episode in range(args.episodes)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate, checkpoint, args.scope, task, episode, output,
                               args.max_steps, args.seed_offset, args.device)
                   for checkpoint, task, episode in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
            summarize(rows, output)
    print(json.dumps(summarize(rows, output), indent=2), flush=True)
    if any(row["status"] != "complete" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
