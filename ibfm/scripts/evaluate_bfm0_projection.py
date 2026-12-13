"""Paired formal-task success rates for privileged Teacher-guided BFM-Zero projection."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = {task: ROOT / "tasks" / task / "run_interactive.sh" for task in ("push_box", "carry_box", "kick_box")}


def checkpoint_digest(model_dir):
    result = hashlib.sha256()
    for name in ("config.json", "init_kwargs.json", "model.safetensors"):
        result.update(name.encode())
        with (model_dir / name).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                result.update(block)
    return result.hexdigest()


def write_summary(output, rows):
    with (output / "bfm0lp_closed_loop_trials.csv").open("w", newline="") as stream:
        fields = ("task", "seed", "mode", "success", "ever_success", "fell", "steps", "termination_reason",
                  "seconds", "projection_mae_rad", "projection_rmse_rad")
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for task in TASKS:
        for mode in ("original_teacher", "bfm0_teacher_guided_projection"):
            group = [row for row in rows if row["task"] == task and row["mode"] == mode]
            if group:
                summary.append({"task": task, "mode": mode, "episodes": len(group),
                                "successes": sum(row["success"] for row in group),
                                "success_rate": sum(row["success"] for row in group) / len(group),
                                "falls": sum(row["fell"] for row in group)})
    (output / "bfm0lp_closed_loop_summary.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", choices=("all", *TASKS), default="all")
    parser.add_argument("--seeds-per-task", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=4728)
    parser.add_argument("--fit-steps", type=int, default=96)
    parser.add_argument("--dls-steps", type=int, default=6)
    parser.add_argument("--fit-mse", type=float, default=1e-5)
    parser.add_argument("--gpu-duty-cycle", type=float, default=0.1)
    parser.add_argument("--gpu-id", default="0", help="Physical GPU index or UUID visible only to this experiment")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings["source_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    settings["checkpoint_sha256"] = checkpoint_digest(args.model_dir)
    config_path = args.output_dir / "bfm0lp_run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != settings:
            raise ValueError("Output directory already belongs to a different experiment configuration")
    else:
        config_path.write_text(json.dumps(settings, indent=2))
    tasks = tuple(TASKS) if args.task == "all" else (args.task,)
    rows = []
    for task in tasks:
        task_index = tuple(TASKS).index(task)
        for index in range(args.seeds_per_task):
            seed = 1000000 + args.seed + task_index * 10000 + index
            rng = np.random.default_rng(seed)
            parameters = {
                "INITIAL_DISTANCE": str(rng.uniform(0.8, 1.2)),
                "GOAL_OFFSET_X": str(rng.uniform(1.8, 2.2)),
                "GOAL_OFFSET_Y": str(rng.uniform(-0.3, 0.3)),
                "SCENE_SEED": str(seed), "HEIGHT_SEED": str(seed + 10000007),
                "ROBOT_BOX_DISTANCE_MIN": "1.3", "ROBOT_BOX_DISTANCE_MAX": "1.7",
            }
            paired = []
            for project in (False, True):
                mode = "bfm0" if project else "teacher"
                trial = args.output_dir / task / f"bfm0lp_seed_{seed}" / mode
                evaluation_dir = trial / "evaluation"
                result_path = evaluation_dir / "bfm0lp_evaluation.json"
                trial.mkdir(parents=True, exist_ok=True)
                (trial / "bfm0lp_scenario.json").write_text(json.dumps(parameters, indent=2))
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                else:
                    environment = dict(os.environ, **parameters)
                    environment.update({
                        "HEADLESS": "1", "VIEWER": "0", "SAVE_MP4": "0", "MAX_STEPS": str(args.max_steps),
                        "MUJOCO_GL": "egl", "MUJOCO_GL_BACKEND": "egl", "GPU_ID": args.gpu_id,
                        "UFO_PUSH_DEVICE": "cpu", "UFO_PUSH_CUDA_VISIBLE_DEVICES": args.gpu_id,
                        "UFO_D435I_CAPTURE": "0", "UFO_COLLECT_OBJECT_STATE": "0",
                        "OUTPUT_ROOT": str(trial / "native_rollout"), "RECORD_TAG": f"bfm0lp_{seed}_{mode}",
                        "SCENE_DIR": str(trial / "scene"), "RELOCATE_AFTER_SECONDS": "1000000",
                        "UFO_BFM0_EVAL_DIR": str(evaluation_dir), "UFO_BFM0_PROJECT": str(int(project)),
                        "UFO_BFM0_MODEL_DIR": str(args.model_dir.resolve()), "UFO_BFM0_SEED": str(seed),
                        "UFO_BFM0_FIT_STEPS": str(args.fit_steps), "UFO_BFM0_DLS_STEPS": str(args.dls_steps),
                        "UFO_BFM0_FIT_MSE": str(args.fit_mse), "UFO_BFM0_DUTY_CYCLE": str(args.gpu_duty_cycle),
                        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT),
                        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    })
                    print(f"[bfm0lp-eval] start {task} seed={seed} mode={mode}", flush=True)
                    with (trial / "bfm0lp_run.log").open("w") as log:
                        process = subprocess.run(["bash", str(TASKS[task]), f"bfm0lp_{seed}_{mode}"],
                                                 cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
                    if process.returncode or not result_path.exists():
                        raise RuntimeError(f"Invalid rollout; inspect {trial / 'bfm0lp_run.log'}")
                    result = json.loads(result_path.read_text())
                if not result["valid"]:
                    raise RuntimeError(f"Incomplete rollout cannot enter success-rate denominator: {result_path}")
                expected_mode = "bfm0_teacher_guided_projection" if project else "original_teacher"
                if (result["commit"] != settings["source_commit"] or result["task"] != task
                        or result["mode"] != expected_mode):
                    raise RuntimeError(f"Rollout belongs to a different source version or task: {result_path}")
                result["seed"] = seed
                paired.append(result)
                print(f"[bfm0lp-eval] done {task} seed={seed} mode={mode} success={result['success']} steps={result['steps']}", flush=True)
            first, second = paired
            if first["physics_sha256"] != second["physics_sha256"]:
                raise RuntimeError(f"Paired physics differ: {task} seed={seed}")
            for key in ("initial_qpos", "initial_qvel", "initial_mocap_pos", "initial_mocap_quat", "goal"):
                if not np.allclose(first[key], second[key], rtol=0, atol=1e-9):
                    raise RuntimeError(f"Paired initial {key} differs: {task} seed={seed}")
            (args.output_dir / task / f"bfm0lp_seed_{seed}" / "bfm0lp_pair_verified.json").write_text(
                json.dumps({"physics_sha256": first["physics_sha256"], "initial_state_matched": True}, indent=2)
            )
            rows.extend(paired)
            write_summary(args.output_dir, rows)
    print((args.output_dir / "bfm0lp_closed_loop_summary.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
