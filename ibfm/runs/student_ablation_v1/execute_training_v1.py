"""Fixed commands for this experiment run; no simulation or training loop is reimplemented."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from humanoidverse.agents.buffers.student_dataset import StudentDataset

PYTHON = ROOT / ".venv/bin/python"
TASKS = ROOT / "data/ibfm_teacher_tasks_270_v1"
BEHAVIOR = ROOT / "data/ibfm_teacher_behavior_90_v1"
CF270 = ROOT / "data/student_tasks270_cf4_v1"
CF360 = ROOT / "data/student_tasks270_behavior90_cf4_v1"


def wait_data(roots, expected):
    previous = None
    while True:
        paths = sorted(path for root in roots for path in root.glob("*/episode_*.h5"))
        if len(paths) != previous:
            print("WAIT_DATA", len(paths), "/", expected, flush=True)
            previous = len(paths)
        if len(paths) > expected:
            raise RuntimeError(f"Unexpected extra episodes: {len(paths)} > {expected}")
        ready = len(paths) == expected
        if ready:
            for path in paths:
                try:
                    with h5py.File(path, "r") as episode:
                        ready &= int(episode.attrs["finalized"]) == 1
                except BlockingIOError:
                    ready = False
                    break
        if ready:
            dataset = StudentDataset(episode_paths=paths)
            stats = {}
            for index, path in enumerate(dataset.episode_paths):
                episode = dataset[index]
                for key in ("robot_state", "last_action", "history_actor", "z", "raw_action", "current_action"):
                    if not torch.isfinite(episode[key]).all():
                        raise ValueError(f"Nonfinite training data: {path} {key}")
                with h5py.File(path, "r") as saved:
                    if saved.attrs["termination_reason"] not in ("task_complete", "max_steps"):
                        raise ValueError(f"Incomplete episode: {path}")
                    task = f"{path.parents[1].name}/{path.parent.name}"
                    count = stats.setdefault(task, {"episodes": 0, "frames": 0, "physical_successes": 0})
                    count["episodes"] += 1
                    count["frames"] += len(episode["z"])
                    count["physical_successes"] += int(saved.attrs["success"] == 1)
            return dataset.episode_paths, stats
        time.sleep(30)


def run(command, label, gpu, required_mib=6144):
    while True:
        free = subprocess.check_output([
            "nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ], text=True)
        if int(free.strip()) >= required_mib:
            break
        print("WAIT_GPU", gpu, free.strip(), required_mib, label, flush=True)
        time.sleep(30)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (HERE / "commands.jsonl").open("a") as saved:
        saved.write(json.dumps({"label": label, "gpu": gpu, "command": [str(item) for item in command],
                                "started": time.time()}) + "\n")
    print("START", label, "GPU", gpu, flush=True)
    with (HERE / f"logs/{label}.log").open("x") as log:
        subprocess.run([str(item) for item in command], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print("DONE", label, flush=True)


def train(label, method, roots, gpu, cf=None, augmentation=False):
    work = HERE / f"train/{label}"
    if work.exists():
        raise FileExistsError(work)
    command = [
        PYTHON, "-m", "humanoidverse.train_student_bc",
        "--teacher-model-dir", ROOT.parent / "checkpoints/ibfm-166m/model",
        "--dataset-roots", *roots, "--work-dir", work,
        "--distillation-method", method, "--action-target", "raw_action",
        "--seed", "4728", "--epochs", "100", "--batch-size", "8", "--sequence-length", "64",
        "--learning-rate", "1e-4", "--weight-decay", "1e-4", "--max-grad-norm", "1.0",
        "--device", "cuda:0",
    ]
    if cf:
        command += ["--counterfactual-root", cf, "--counterfactual-k", "4"]
    if augmentation:
        command += ["--depth-augmentation"]
    run(command, "train_" + label, gpu, 6144 if method in ("feature", "fb_value", "counterfactual_fb_value") else 4096)


def generate(paths, cf, label, gpu):
    run([
        PYTHON, "scripts/prepare_student_distillation.py", "generate",
        "--checkpoint-dir", ROOT.parent / "checkpoints/ibfm-166m", "--device", "cuda",
        "--tolerance", "1e-5", "--train-episode-paths", *paths, "--episode-paths", *paths,
        "--counterfactual-root", cf, "--counterfactual-k", "4", "--seed", "4728",
        "--near-duplicate-l2", "1e-3",
    ], label, gpu)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=("gpu0", "gpu2", "gpu3", "gpu4", "gpu5"), required=True)
    args = parser.parse_args()
    paths, stats = wait_data([TASKS], 270)
    with (HERE / f"dataset_tasks270_{args.track}.json").open("w") as output:
        json.dump({"roots": [str(TASKS)], "stats": stats, "paths": [str(path) for path in paths]}, output, indent=2)
    if args.track == "gpu0":
        train("baseline270", "baseline", [TASKS], 0)
        while not (CF360 / "manifest.json").is_file():
            print("WAIT_CF360", flush=True)
            time.sleep(30)
        train("counterfactual360", "counterfactual", [TASKS, BEHAVIOR], 0, cf=CF360)
    elif args.track == "gpu2":
        train("feature270", "feature", [TASKS], 2)
    elif args.track == "gpu3":
        all_paths, all_stats = wait_data([TASKS, BEHAVIOR], 360)
        (HERE / "dataset_tasks270_behavior90.json").write_text(json.dumps(
            {"roots": [str(TASKS), str(BEHAVIOR)], "stats": all_stats,
             "paths": [str(path) for path in all_paths]}, indent=2,
        ) + "\n")
        generate(all_paths, CF360, "prepare_cf360", 3)
        train("fb_value270", "fb_value", [TASKS], 3)
    elif args.track == "gpu4":
        train("depth_aug270", "baseline", [TASKS], 4, augmentation=True)
        while not (CF360 / "manifest.json").is_file():
            print("WAIT_CF360", flush=True)
            time.sleep(30)
        train("counterfactual_fb360", "counterfactual_fb_value", [TASKS, BEHAVIOR], 4, cf=CF360)
    else:
        generate(paths, CF270, "prepare_cf270", 5)
        train("counterfactual270", "counterfactual", [TASKS], 5, cf=CF270)
    (HERE / f"training_{args.track}_complete.json").write_text(json.dumps({"completed": True, "epochs": 100}) + "\n")


if __name__ == "__main__":
    main()
