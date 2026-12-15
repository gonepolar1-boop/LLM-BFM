"""Classic Exp01 or fixed-budget fine DAgger with probability or blended execution."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import h5py
import numpy as np

from scripts.evaluate_student_bc import TASKS, rollout_environment, run_evaluation, scenario_parameters


ROOT = Path(__file__).resolve().parents[1]
SCENE_SEED = 20461212
MAX_STEPS = 3000
POST_SUCCESS_STEPS = 100
FINE_MODES = {"exp01": "probability", "exp04": "blend"}
FINE_SEED = 21161212
VALIDATION_SEED = 21561212
TEST_SEED = 21861212


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def offline_episodes(root, *, fine=False):
    paths = sorted(root.glob("*/episode_*.h5"))
    counts = dict.fromkeys(TASKS, 0)
    frames = 0
    for path in paths:
        with h5py.File(path, "r") as episode:
            attrs = episode.attrs
            if attrs["schema_version"] != 3 or not attrs["finalized"] or attrs["num_steps"] <= 0:
                raise ValueError(f"Invalid Teacher episode: {path}")
            if fine:
                task_offset = 1000 * tuple(TASKS).index(attrs["task"])
                seed = int(attrs["seed"])
                if any(0 <= seed - base - task_offset < n for base, n in ((VALIDATION_SEED, 10), (TEST_SEED, 30))):
                    raise ValueError(f"Held-out seed in offline data: {path}")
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
        valid_end = success or timeout
        if expected["dagger_method"] == "fine":
            stalled = reason == "stalled_fall" and evaluation["fallen"] and not attrs["success"]
            valid_end = (timeout or stalled) and evaluation["termination_reason"] == reason
        if not valid_end or not 0 < steps <= MAX_STEPS:
            raise ValueError(f"Invalid episode ending: {path}")
        for flag, terminal in (("terminated", success), ("truncated", not success)):
            values = episode[flag][:]
            if values.shape != (steps,) or values[:-1].any() or bool(values[-1]) != bool(terminal):
                raise ValueError(f"Invalid {flag} flags: {path}")
        for name in ("raw_action", "student_raw_action", "executed_raw_action", "current_action"):
            if episode[f"actions/{name}"].shape != (steps, 29):
                raise ValueError(f"Invalid {name}: {path}")
    return path


def collect_one(output, checkpoint, version, index, gpu, student_weight=None, action_mode="probability"):
    fine = student_weight is not None
    group, task_index = index // (12 if fine else 90), index % 3
    task = tuple(TASKS)[task_index]
    method = "fine" if fine else "exp01"
    base = FINE_SEED if fine else SCENE_SEED
    seed = base + index
    action_seed = int(np.random.SeedSequence(
        [base, 0xAC710, index, task_index]
    ).generate_state(1, dtype=np.uint32)[0])
    alpha = f"{student_weight if fine else min(1.0, 0.2 + 0.8 * index / 270.0):.12g}"
    expected = {
        "task": task, "schema_version": 3, "finalized": 1, "dagger_capture": 1,
        "dagger_method": method, "dagger_action_mode": action_mode,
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
        "UFO_DAGGER_METHOD": method, "UFO_DAGGER_ACTION_MODE": action_mode,
        "UFO_POST_SUCCESS_STEPS": str(MAX_STEPS if fine else POST_SUCCESS_STEPS),
        "UFO_STUDENT_EVAL_DIR": str(directory / "student_evaluation"),
        "UFO_DAGGER_CAPTURE": "1", "UFO_DAGGER_ALPHA": alpha,
        "UFO_DAGGER_ACTION_SEED": str(action_seed), "UFO_DAGGER_BATCH": str(group),
        "UFO_DAGGER_GLOBAL_EPISODE_INDEX": str(index), "UFO_DAGGER_POLICY_VERSION": version,
    })
    log = directory / "run.log"
    print(f"[{method}] episode {index + 1} {task} | {action_mode} alpha={alpha} | {log}", flush=True)
    with log.open("w") as stream:
        subprocess.run(["bash", TASKS[task], tag], cwd=ROOT, env=env, check=True,
                       stdout=stream, stderr=subprocess.STDOUT)
    path = collected_episode(directory, expected)
    marker = case / "completed.tmp"
    marker.write_text(directory.name + "\n")
    marker.replace(completed)
    return path


def assess(args, checkpoint, output, *, test=False):
    """Use a disjoint fixed scene bank for validation and a single locked test."""
    options = SimpleNamespace(
        checkpoint=checkpoint, output_dir=output, task="all", arm="student",
        episodes_per_task=30 if test else 10, max_steps=MAX_STEPS,
        seed=TEST_SEED if test else VALIDATION_SEED, workers=args.workers, gpu=args.gpu,
        save_mp4=test and args.save_mp4, render_size=480, video_fps=25,
    )
    rows = run_evaluation(options, resume=args.resume)
    if not test and output.name != "round_00":
        # Compare the realized initial physics and PD settings, not just the seeds.
        for row in rows:
            case = Path(row["task"]) / f"episode_{row['episode']:03d}" / "student/evaluation.json"
            initial = json.loads((output.parent / "round_00" / case).read_text())["initial_state"]
            if json.loads((output / case).read_text())["initial_state"] != initial:
                raise ValueError(f"Validation initial state changed: {case}")
    wins = {task: sum(r["final_success"] for r in rows if r["task"] == task) for task in TASKS}
    return {
        "checkpoint": str(checkpoint), "episodes": len(rows), "wins": wins,
        "final": sum(wins.values()), "final_success_rate": sum(wins.values()) / len(rows),
        "falls": sum(r["fallen"] for r in rows),
        "ever": sum(r["ever_success"] for r in rows),
        "hold_s": float(np.mean([r["longest_success_s"] for r in rows])),
    }


def score(result):
    # Equal-sized tasks: total wins ranks exactly like macro final success.
    return (result["final"], -result["falls"], min(result["wins"].values()),
            result["ever"], result["hold_s"])


def collect_fine(args, checkpoint, output, group, fall_history):
    version = sha256(checkpoint)
    # Match collection schedules and replay rules across both arms. Alpha is
    # a selection probability in Exp01 and a linear action weight in Exp04.
    weights = {}
    for task in TASKS:
        falls = [fell for previous in fall_history[-2:] for fell in previous[task]]
        assisted = group < 6 or sum(falls) * 2 >= len(falls)
        weights[task] = (1.0, 1.0, 0.8, 0.5) if assisted else (1.0, 1.0, 1.0, 0.8)

    # One frozen checkpoint for this whole round, independent of worker completion order.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(collect_one, output, checkpoint, version, group * 12 + i, args.gpu,
                        weights[task][i // 3], FINE_MODES[args.fine])
            for i, task in enumerate(list(TASKS) * 4)
        ]
        paths = [job.result() for job in jobs]
    falls = {task: [] for task in TASKS}
    for path in paths:
        result = json.loads((path.parents[2] / "student_evaluation/evaluation.json").read_text())
        if result["dagger_alpha"] == 1.0:
            falls[result["task"]].append(result["fallen"])
    fall_history.append(falls)
    print(f"[fine] round {group + 1} pure Student falls: "
          + ", ".join(f"{t}={sum(v)}/{len(v)}" for t, v in falls.items()), flush=True)
    return paths, version


def run_fine(args, checkpoint, paths, output):
    import torch
    from humanoidverse.train_student_dagger import train_round

    best = None
    validation, fall_history = [], []
    for number in range(args.max_rounds + 1):
        if number:
            batch, version = collect_fine(args, checkpoint, output, number - 1, fall_history)
            paths.extend(batch)
            checkpoint = train_round(
                checkpoint, version, paths, output / "training", number - 1, output / "cache",
                recent=paths[max(270, len(paths) - 36):], action_mode=FINE_MODES[args.fine],
            )
            torch.cuda.empty_cache()
        if number % 3:
            continue

        # Include BC100 as a candidate so a worse final round cannot displace it.
        result = assess(args, checkpoint, output / "validation" / f"round_{number:02d}")
        result["round"] = number
        validation.append(result)
        if best is None or score(result) > score(best):
            best = result

        # Validation ranks checkpoints but never rewinds the policy or optimizer.
        summary = {"method": args.fine, "best": best, "validation": validation,
                   "rounds_completed": number, "latest_checkpoint": str(checkpoint)}
        (output / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[fine] validation {number}: {result['wins']} falls={result['falls']}/30 "
              f"ever={result['ever']}/30 hold={result['hold_s']:.2f}s best={best['round']}", flush=True)

    # Only the locked test uses the best validation checkpoint (possibly BC100).
    best_path = Path(best["checkpoint"])
    selected = output / "best.pt"
    digest = sha256(best_path)
    if selected.exists():
        if sha256(selected) != digest:
            raise ValueError("Selected model changed after test selection was locked")
    else:
        temporary = selected.with_suffix(".tmp")
        shutil.copyfile(best_path, temporary)
        temporary.replace(selected)
    summary.update(stop_reason="round_limit", selected_sha256=digest)
    (output / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[{args.fine}] completed {number} rounds, testing round {best['round']}", flush=True)
    test = assess(args, selected, output / "test", test=True)
    (output / "test/result.json").write_text(json.dumps(test, indent=2) + "\n")
    print(f"[fine] test: {test['wins']} final={test['final']}/90 ({test['final_success_rate']:.1%}) "
          f"falls={test['falls']}/90 "
          f"ever={test['ever']}/90 hold={test['hold_s']:.2f}s", flush=True)


def main():
    run_root = Path("runs/student_bc_dagger_v1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-checkpoint", type=Path, default=run_root / "student_bc_270_v1/final.pt")
    parser.add_argument("--offline-dataset", type=Path, default=Path("data/ibfm_teacher_270_episodes"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--fine", nargs="?", const="exp01", choices=FINE_MODES,
                        help="Shared fine replay: exp01 samples one action, exp04 blends both")
    parser.add_argument("--max-rounds", type=int, default=36, help="Full training budget, multiple of three")
    parser.add_argument("--save-mp4", action="store_true", help="Record only the final 90 fine DAgger test cases")
    parser.add_argument("--gpu", type=int, required=True, help="Physical CUDA and EGL index")
    parser.add_argument("--workers", type=int,
                        help="Concurrent MuJoCo launchers (default: 4 with --fine, otherwise 2)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers is None:
        args.workers = 4 if args.fine else 2
    if args.gpu < 0 or args.workers < 1:
        parser.error("Expected a nonnegative GPU index and at least one worker")
    if args.fine and (args.max_rounds < 3 or args.max_rounds % 3):
        parser.error("--max-rounds must be a positive multiple of three")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from humanoidverse.train_student_dagger import train_round

    checkpoint = args.initial_checkpoint.resolve(strict=True)
    offline = args.offline_dataset.resolve(strict=True)
    default_output = (Path("runs/student_dagger_fine_v2") / args.fine if args.fine
                      else run_root / "student_dagger_exp01_v1")
    output = (args.output_dir or default_output).resolve()
    if output.is_relative_to(offline) or output.is_relative_to(checkpoint.parent):
        parser.error("Choose a separate DAgger output directory")
    paths = offline_episodes(offline, fine=args.fine)
    bc = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if bc["epoch"] != 100 or bc["train_config"]["action_target"] != "raw_action":
        raise ValueError("DAgger requires a raw_action BC100 checkpoint")
    # BC100 records the original absolute paths. The task and filename identify each episode.
    if sorted(Path(p).parts[-2:] for p in bc["episode_paths"]) != sorted(p.parts[-2:] for p in paths):
        raise ValueError("BC100 and the offline dataset must use the same 270 episodes")
    del bc
    config = {
        "method": "exp01", "initial_checkpoint": str(checkpoint),
        "initial_sha256": sha256(checkpoint), "offline_dataset": str(offline),
        "scene_seed": SCENE_SEED, "max_steps": MAX_STEPS, "post_success_steps": POST_SUCCESS_STEPS,
    }
    if args.fine:
        config.update(
            method="fine", experiment=args.fine, action_mode=FINE_MODES[args.fine],
            scene_seed=FINE_SEED, post_success_steps=MAX_STEPS, save_mp4=args.save_mp4,
            early_stopping=False, continue_from="latest",
            validation_seed=VALIDATION_SEED, test_seed=TEST_SEED, max_rounds=args.max_rounds,
        )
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

    if args.fine:
        run_fine(args, checkpoint, paths, output)
        return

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
