"""Paired Teacher/Student evaluation through the three original task launchers."""

from __future__ import annotations

import argparse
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
    "execution_adjustment_rmse", "z_change_count", "num_steps", "termination_reason",
)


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
    args = parser.parse_args()
    if min(args.episodes_per_task, args.max_steps, args.render_size, args.video_fps) <= 0:
        parser.error("Episode count, max steps, render size and video FPS must be positive")
    if args.gpu < 0:
        parser.error("gpu must be a nonnegative physical GPU index")
    root = Path(__file__).resolve().parents[1]
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["checkpoint"] = str(checkpoint)
    config["git_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    config["git_dirty"] = bool(subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=root, text=True
    ).strip())
    config["protocol"] = "Paired new scenes; Teacher CPU; Student Actor CUDA; Teacher oracle dynamic z and original guard"
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    tasks = list(TASKS) if args.task == "all" else [args.task]
    for task in tasks:
        for episode in range(args.episodes_per_task):
            seed = args.seed + list(TASKS).index(task) * 1000 + episode
            rng = np.random.default_rng(seed)
            pair_dir = output / task / f"episode_{episode:03d}"
            pair_dir.mkdir(parents=True)
            scenario = {
                "SCENE_SEED": str(seed),
                "HEIGHT_SEED": str(seed),
                "INITIAL_DISTANCE": str(rng.uniform(0.8, 1.2)),
                "GOAL_OFFSET_X": str(rng.uniform(1.8, 2.2)),
                "GOAL_OFFSET_Y": str(rng.uniform(-0.3, 0.3)),
            }
            if task == "carry_box":
                scenario.update({
                    "SCENE_DIR": str(pair_dir / "scene"),
                    "ROBOT_BOX_DISTANCE_MIN": "1.5",
                    "ROBOT_BOX_DISTANCE_MAX": "2.0",
                    "TARGET_HEIGHT": "0.65",
                })
            (pair_dir / "scenario.json").write_text(json.dumps(scenario, indent=2) + "\n")
            pair = {}
            for arm in ("teacher", "student"):
                arm_dir = pair_dir / arm
                arm_dir.mkdir()
                env = os.environ.copy()
                env.update(scenario)
                env.update({
                    "CUDA_VISIBLE_DEVICES": str(args.gpu),
                    "GPU_ID": str(args.gpu),
                    "UFO_PUSH_CUDA_VISIBLE_DEVICES": str(args.gpu),
                    "MUJOCO_EGL_DEVICE_ID": str(args.gpu),
                    "MUJOCO_GL": "egl",
                    "MUJOCO_GL_BACKEND": "egl",
                    "PYOPENGL_PLATFORM": "egl",
                    "UFO_PUSH_DEVICE": "cpu",
                    "HEADLESS": "1",
                    "VIEWER": "0",
                    "MAX_STEPS": str(args.max_steps),
                    "SAVE_MP4": "1" if args.save_mp4 else "0",
                    "RENDER_SIZE": str(args.render_size),
                    "VIDEO_FPS": str(args.video_fps),
                    "VIDEO_LABEL": f"{task} | {arm} | seed={seed}",
                    "RECORD_TAG": "rollout",
                    "OUTPUT_ROOT": str(arm_dir),
                    "UFO_D435I_CAPTURE": "1",
                    "UFO_COLLECT_OBJECT_STATE": "0",
                    "UFO_STUDENT_EVAL_DIR": str(arm_dir),
                    "UFO_STUDENT_DEVICE": "cuda",
                    "UFO_STUDENT_CHECKPOINT": str(checkpoint) if arm == "student" else "",
                    "RELOCATE_BOX_X": "0",
                    "RELOCATE_BOX_Y": "0",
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
                print(f"[eval] done: final_success={result['final_success']} "
                      f"ever_success={result['ever_success']} fallen={result['fallen']} "
                      f"goal_distance={result['final_goal_distance_m']:.3f}m "
                      f"elapsed={result['elapsed_seconds']:.1f}s", flush=True)
            if pair["teacher"]["initial_state"] != pair["student"]["initial_state"]:
                raise RuntimeError(f"Teacher/Student initial state or PD settings differ: {pair_dir}")
            for arm, result in pair.items():
                row = {field: result[field] for field in FIELDS if field not in ("episode", "seed")}
                rows.append({**row, "episode": episode, "seed": seed})
            with (output / "metrics.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            aggregate = []
            for group_task in tasks:
                for group_arm in ("teacher", "student"):
                    group = [row for row in rows if row["task"] == group_task and row["arm"] == group_arm]
                    if group:
                        aggregate.append({
                            "task": group_task, "arm": group_arm, "episodes": len(group),
                            "final_success_rate": float(np.mean([row["final_success"] for row in group])),
                            "ever_success_rate": float(np.mean([row["ever_success"] for row in group])),
                            "fall_rate": float(np.mean([row["fallen"] for row in group])),
                            "mean_final_goal_distance_m": float(np.mean([row["final_goal_distance_m"] for row in group])),
                        })
            (output / "summary.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    print(f"[eval] complete: metrics={output / 'metrics.csv'} summary={output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
