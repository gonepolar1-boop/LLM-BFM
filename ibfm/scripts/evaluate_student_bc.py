"""Paired Teacher/Student evaluation through the three original task launchers."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np


TASKS = {
    "push_box": "tasks/push_box/run_interactive.sh",
    "carry_box": "tasks/carry_box/run_interactive.sh",
    "kick_box": "tasks/kick_box/run_interactive.sh",
}
FIELDS = (
    "task", "episode", "arm", "seed", "final_success", "ever_success", "fallen",
    "fall_count", "first_fall_time_s", "final_goal_distance_m", "raw_action_rmse",
    "execution_adjustment_rmse", "z_change_count", "num_steps", "termination_reason", "longest_success_s",
)


def scenario_parameters(task, seed, scene_dir, *, dagger=False):
    params = {"SCENE_SEED": str(seed), "HEIGHT_SEED": str(seed + 100000 if dagger else seed)}
    if task == "carry_box":
        params.update({
            "SCENE_DIR": str(scene_dir), "ROBOT_BOX_DISTANCE_MIN": "1.5",
            "ROBOT_BOX_DISTANCE_MAX": "2.0", "TARGET_HEIGHT": "0.65",
        })
    else:
        rng = np.random.default_rng(seed)
        # Match the original DAgger launcher precision and paired evaluation seeds.
        precision = ".12g" if dagger else ""
        params.update({
            "INITIAL_DISTANCE": format(rng.uniform(0.8, 1.2), precision),
            "GOAL_OFFSET_X": format(rng.uniform(1.8, 2.2), precision),
            "GOAL_OFFSET_Y": format(rng.uniform(-0.3, 0.3), precision),
        })
    return params


def rollout_environment(gpu, checkpoint, output, max_steps):
    return {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu), "GPU_ID": str(gpu),
        "UFO_PUSH_CUDA_VISIBLE_DEVICES": str(gpu),
        "MUJOCO_EGL_DEVICE_ID": os.environ.get("MUJOCO_EGL_DEVICE_ID", str(gpu)),
        "MUJOCO_GL": "egl", "MUJOCO_GL_BACKEND": "egl", "PYOPENGL_PLATFORM": "egl",
        "UFO_PUSH_DEVICE": "cpu", "HEADLESS": "1", "VIEWER": "0",
        "MAX_STEPS": str(max_steps), "OUTPUT_ROOT": str(output),
        "UFO_D435I_CAPTURE": "1", "UFO_COLLECT_OBJECT_STATE": "0", "UFO_DAGGER_CAPTURE": "0",
        "UFO_STUDENT_EVAL_DIR": str(output), "UFO_STUDENT_DEVICE": "cuda",
        "UFO_STUDENT_CHECKPOINT": str(checkpoint) if checkpoint else "",
        "RELOCATE_BOX_X": "0", "RELOCATE_BOX_Y": "0",
    }


def evaluate_case(args, root, checkpoint, output, arms, task, episode, resume=False):
    seed = args.seed + list(TASKS).index(task) * 1000 + episode
    pair_dir = output / task / f"episode_{episode:03d}"
    scenario = scenario_parameters(task, seed, pair_dir / "scene")
    if resume and pair_dir.exists():
        # Fine DAgger runs Student-only validation/test. Preserve interrupted attempts.
        result_path = pair_dir / "student/evaluation.json"
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result["finalized"] and result["num_steps"] == args.max_steps:
                if (result["student_checkpoint"] != str(checkpoint)
                        or json.loads((pair_dir / "scenario.json").read_text()) != scenario):
                    raise ValueError(f"Different evaluation checkpoint or scene: {pair_dir}")
                return [dict(episode=episode, seed=seed, **{
                    key: result[key] for key in FIELDS if key not in ("episode", "seed")
                })]
        pair_dir.rename(pair_dir.with_name(f"interrupted_{episode:03d}_{time.time_ns()}"))
    pair_dir.mkdir(parents=True)
    (pair_dir / "scenario.json").write_text(json.dumps(scenario, indent=2) + "\n")
    pair = {}
    for arm in arms:
        arm_dir = pair_dir / arm
        arm_dir.mkdir()
        env = rollout_environment(args.gpu, checkpoint if arm == "student" else None, arm_dir, args.max_steps)
        env.update(scenario)
        env.update({
            "SAVE_MP4": "1" if args.save_mp4 else "0",
            "RENDER_SIZE": str(args.render_size), "VIDEO_FPS": str(args.video_fps),
            "VIDEO_LABEL": f"{task} | {arm} | seed={seed}", "RECORD_TAG": "rollout",
        })
        command = ["bash", TASKS[task], "rollout"]
        print(f"[eval] {task} episode={episode + 1}/{args.episodes_per_task} "
              f"arm={arm} seed={seed}; log={arm_dir / 'run.log'}", flush=True)
        started = time.monotonic()
        with (arm_dir / "run.log").open("w") as log:
            subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((arm_dir / "evaluation.json").read_text())
        if not result["finalized"] or result["num_steps"] != args.max_steps:
            raise RuntimeError(f"Incomplete rollout: {arm_dir}")
        result["elapsed_seconds"] = time.monotonic() - started
        pair[arm] = result
        print(f"[eval] {task} episode={episode + 1} arm={arm} done: final_success={result['final_success']} "
              f"ever_success={result['ever_success']} fallen={result['fallen']} "
              f"goal_distance={result['final_goal_distance_m']:.3f}m "
              f"elapsed={result['elapsed_seconds']:.1f}s", flush=True)
    if len(pair) == 2 and pair["teacher"]["initial_state"] != pair["student"]["initial_state"]:
        raise RuntimeError(f"Teacher/Student initial state or PD settings differ: {pair_dir}")
    rows = []
    for arm, result in pair.items():
        row = {field: result[field] for field in FIELDS if field not in ("episode", "seed")}
        rows.append({**row, "episode": episode, "seed": seed})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", choices=("all", *TASKS), default="all")
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--gpu", type=int, default=1, help="Physical GPU index for Student CUDA and MuJoCo EGL")
    parser.add_argument("--save-mp4", action="store_true")
    parser.add_argument("--render-size", type=int, default=480)
    parser.add_argument("--video-fps", type=int, default=25)
    parser.add_argument("--arm", choices=("teacher", "student", "both"), default="both")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if min(args.workers, args.episodes_per_task, args.max_steps, args.render_size, args.video_fps) <= 0:
        parser.error("Workers, episode count, max steps, render size and video FPS must be positive")
    if args.gpu < 0:
        parser.error("gpu must be a nonnegative physical GPU index")
    run_evaluation(args)


def run_evaluation(args, *, resume=False):
    root = Path(__file__).resolve().parents[1]
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=resume)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["checkpoint"] = str(checkpoint)
    config["git_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    config["git_dirty"] = bool(subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=root, text=True
    ).strip())
    config["protocol"] = "Fixed evaluation seeds; Teacher CPU; Student Actor CUDA; Teacher oracle dynamic z and original guard"
    config_path = output / "config.json"
    if resume and config_path.exists():
        previous = json.loads(config_path.read_text())
        if any(config[k] != previous[k] for k in ("seed", "checkpoint", "arm", "task", "max_steps", "episodes_per_task")):
            raise ValueError(f"Different evaluation configuration: {output}")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    tasks = list(TASKS) if args.task == "all" else [args.task]
    arms = ("teacher", "student") if args.arm == "both" else (args.arm,)
    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        cases = [
            pool.submit(evaluate_case, args, root, checkpoint, output, arms, task, episode, resume)
            for task in tasks for episode in range(args.episodes_per_task)
        ]
        for case in cases:
            rows.extend(case.result())
            with (output / "metrics.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            aggregate = []
            for group_task in tasks:
                for group_arm in arms:
                    group = [row for row in rows if row["task"] == group_task and row["arm"] == group_arm]
                    if group:
                        aggregate.append({
                            "task": group_task, "arm": group_arm, "episodes": len(group),
                            "final_success_rate": float(np.mean([row["final_success"] for row in group])),
                            "ever_success_rate": float(np.mean([row["ever_success"] for row in group])),
                            "fall_rate": float(np.mean([row["fallen"] for row in group])),
                            "mean_final_goal_distance_m": float(np.mean([row["final_goal_distance_m"] for row in group])),
                            "mean_longest_success_s": float(np.mean([row["longest_success_s"] for row in group])),
                        })
            (output / "summary.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    finally:
        pool.shutdown(cancel_futures=True)
    print(f"[eval] complete: metrics={output / 'metrics.csv'} summary={output / 'summary.json'}", flush=True)
    return rows


if __name__ == "__main__":
    main()
