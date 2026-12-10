from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

import h5py
import numpy as np


REPO = Path("/data/zhuobuzhen/I-BFM-Code-student-ablation/ibfm")
DATA_ROOT = REPO / "data/ibfm_teacher_behavior_90_v1"
RUN_ROOT = REPO / "runs/student_ablation_v1/collection/behavior"
PLAN_PATH = DATA_ROOT / "manifest.json"


def _json_value(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _load_manifest():
    manifest = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if len(manifest["episodes"]) != 90:
        raise ValueError("Expected 90 explicit behavior episodes in the plan.")
    return manifest


def _collect_one(row: dict) -> dict:
    seed = int(row["seed"])
    episode_index = int(row["episode_index"])
    task_dir = DATA_ROOT / "push_box"
    expected_file = task_dir / f"episode_{episode_index:06d}.h5"
    if expected_file.exists():
        raise FileExistsError(f"Refusing to overwrite existing B episode {expected_file}")

    schedule_path = DATA_ROOT / row["schedule"]
    if not schedule_path.is_file():
        raise FileNotFoundError(schedule_path)
    log_dir = RUN_ROOT / "logs"
    rollout_root = RUN_ROOT / "rollouts"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"seed_{seed}.log"
    if log_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing collection log {log_path}")

    env = os.environ.copy()
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "UFO_POLICY": "teacher",
        "UFO_EVALUATE": "0",
        "UFO_TEACHER_COMPARE": "0",
        "UFO_COLLECT_OBJECT_STATE": "1",
        "UFO_POST_SUCCESS_STEPS": "3001",
        "UFO_EPISODE_START": "100000",
        "UFO_DATASET_ROOT": str(DATA_ROOT),
        "UFO_D435I_CAPTURE": "1",
        "UFO_BEHAVIOR_FAMILY": row["family"],
        "UFO_BEHAVIOR_SCHEDULE": str(schedule_path),
        "MAX_STEPS": "1500",
        "INITIAL_DISTANCE": f"{row['scene']['initial_distance']:.12f}",
        "GOAL_OFFSET_X": "2.0",
        "GOAL_OFFSET_Y": f"{row['scene']['goal_offset_y']:.12f}",
        "SCENE_SEED": str(seed),
        "VIEWER": "0",
        "HEADLESS": "1",
        "SAVE_MP4": "0",
        "OUTPUT_ROOT": str(rollout_root),
        "VIDEO_LABEL": f"Teacher | behavior90 | push_box | {row['family']} | seed {seed}",
        "UFO_PUSH_DEVICE": "cuda",
        "UFO_PUSH_CUDA_VISIBLE_DEVICES": "0",
        "CUDA_VISIBLE_DEVICES": "0",
        "MUJOCO_GL": "egl",
        "MUJOCO_GL_BACKEND": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "MUJOCO_EGL_DEVICE_ID": "0",
        "EGL_DEVICE_ID": "0",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    print(
        f"RUN_START family={row['family']} seed={seed} episode={expected_file} "
        f"schedule={schedule_path} initial_distance={row['scene']['initial_distance']:.6f} "
        f"goal_y={row['scene']['goal_offset_y']:.6f} log={log_path}",
        flush=True,
    )
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.run(
            ["./tasks/push_box/run_interactive.sh", f"behavior_seed_{seed}"],
            cwd=str(REPO),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    attrs = {}
    if expected_file.is_file():
        with h5py.File(expected_file, "r") as episode:
            keys = (
                "task", "episode_id", "finalized", "num_steps", "success",
                "termination_reason", "ever_completed", "post_success_steps_collected",
                "scene_parameters_json",
            )
            attrs = {key: _json_value(episode.attrs[key]) for key in keys if key in episode.attrs}
    row_result = {
        "family": row["family"],
        "seed": seed,
        "episode_index": episode_index,
        "episode_file": str(expected_file) if expected_file.is_file() else None,
        "episode_attrs": attrs,
        "finalized": bool(attrs.get("finalized", 0)),
        "process_returncode": int(process.returncode),
        "log": str(log_path),
        "schedule": str(schedule_path),
    }
    if not row_result["finalized"]:
        row_result["error"] = "HDF5 episode was not finalized."
    elif int(attrs.get("num_steps", 0)) != 1500:
        row_result["warning"] = f"Expected 1500 control steps; recorded {attrs.get('num_steps')}."
    return row_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0, help="Plan row index, inclusive.")
    parser.add_argument("--stop", type=int, default=90, help="Plan row index, exclusive.")
    args = parser.parse_args()
    if not (0 <= args.start < args.stop <= 90):
        raise ValueError("Require 0 <= --start < --stop <= 90.")
    manifest = _load_manifest()
    index_path = RUN_ROOT / "collection_index.json"
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    if index_path.exists():
        results = json.loads(index_path.read_text(encoding="utf-8"))["results"]
    else:
        results = []
    done = {int(item["episode_index"]) for item in results}
    plan_rows = manifest["episodes"][args.start : args.stop]
    for row in plan_rows:
        if int(row["episode_index"]) in done:
            raise ValueError(f"Episode {row['episode_index']} is already in the collection index.")
        result = _collect_one(row)
        results.append(result)
        index_path.write_text(json.dumps({
            "plan_manifest": str(PLAN_PATH),
            "dataset_root": str(DATA_ROOT),
            "task": "push_box",
            "requested_episodes": 90,
            "completed_runs": len(results),
            "finalized_episodes": sum(bool(item["finalized"]) for item in results),
            "family_counts": {
                family: sum(item["family"] == family for item in results)
                for family in ("locomotion", "recovery", "switching")
            },
            "results": results,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"RUN_END family={result['family']} seed={result['seed']} "
            f"rc={result['process_returncode']} finalized={result['finalized']} "
            f"attrs={json.dumps(result['episode_attrs'], sort_keys=True)}",
            flush=True,
        )
        if result["process_returncode"] != 0 or not result["finalized"]:
            print(f"COLLECTION_STOP seed={result['seed']} inspect={result['log']}", flush=True)
            return result["process_returncode"] or 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
