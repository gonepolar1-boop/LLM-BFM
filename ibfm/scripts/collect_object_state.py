#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "push_box": "tasks/push_box/run_interactive.sh",
    "carry_box": "tasks/carry_box/run_interactive.sh",
    "kick_box": "tasks/kick_box/run_interactive.sh",
}
NORMAL_TERMINATION_REASONS = {
    "max_steps",
    "task_complete",
    "environment_reset",
    "normal_exit",
}
SCHEMA3_SHAPES = {
    "state": (64,),
    "last_action": (29,),
    "history_actor": (372,),
    "privileged_self": (463,),
    "object_context": (34,),
    "policy_state_context": (34,),
    "policy_privileged_context": (34,),
    "depth_mm": (72, 128),
    "physical_contact": (2,),
    "discontinuity": (),
    "discontinuity_kind": (),
    "actions/z": (256,),
    "actions/actor_prompt": (256,),
    "actions/raw_action": (29,),
    "actions/current_action": (29,),
    "actions/q_target": (29,),
    "robot/position": (3,),
    "robot/quaternion": (4,),
    "object/position": (3,),
    "object/quaternion": (4,),
    "object/linear_velocity": (3,),
    "object/angular_velocity": (3,),
    "goal_position": (3,),
    "visible_pixels": (),
    "visible": (),
    "image_occupancy": (),
    "phase": (),
    "mode": (),
    "timestamp": (),
    "terminated": (),
    "truncated": (),
}


def _saved_episodes(task_dir: Path, episode_steps: int) -> int:
    total = 0
    for path in task_dir.glob("episode_*.h5"):
        try:
            with h5py.File(path, "r") as episode:
                attrs = episode.attrs
                reason = attrs.get("termination_reason", "")
                if isinstance(reason, bytes):
                    reason = reason.decode("utf-8")
                num_steps = int(attrs.get("num_steps", 0))
                if (
                    int(attrs.get("schema_version", -1)) != 3
                    or int(attrs.get("finalized", 0)) != 1
                    or reason not in NORMAL_TERMINATION_REASONS
                    or num_steps <= 0
                    or num_steps > episode_steps
                ):
                    continue

                datasets: dict[str, h5py.Dataset] = {}
                episode.visititems(
                    lambda name, obj: datasets.__setitem__(name, obj)
                    if isinstance(obj, h5py.Dataset)
                    else None
                )
                if not datasets or any(
                    not dataset.shape or dataset.shape[0] != num_steps
                    for dataset in datasets.values()
                ):
                    continue

                if any(
                    field not in datasets or datasets[field].shape[1:] != shape
                    for field, shape in SCHEMA3_SHAPES.items()
                ):
                    continue
                total += 1
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, OverflowError):
            continue
    return total


def _next_episode_index(task_dir: Path) -> int:
    indices = []
    for path in task_dir.glob("episode_*.h5"):
        try:
            indices.append(int(path.stem.removeprefix("episode_")))
        except ValueError:
            continue
    return max(indices, default=-1) + 1


def _environment(
    task: str,
    index: int,
    dataset_root: Path,
    episode_steps: int,
    post_success_steps: int,
) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        UFO_COLLECT_OBJECT_STATE="1",
        UFO_D435I_CAPTURE="1",
        UFO_DATASET_ROOT=str(dataset_root),
        UFO_POST_SUCCESS_STEPS=str(post_success_steps),
        SAVE_MP4="0",
        MAX_STEPS=str(episode_steps),
    )
    if task in ("push_box", "kick_box"):
        seed = 166559744 + index
        rng = np.random.default_rng(seed)
        env.update(
            VIEWER="0",
            MUJOCO_GL="egl",
            SCENE_SEED=str(seed),
            INITIAL_DISTANCE=np.format_float_positional(rng.uniform(0.8, 1.2), unique=True, trim="-"),
            GOAL_OFFSET_X=np.format_float_positional(rng.uniform(1.8, 2.2), unique=True, trim="-"),
            GOAL_OFFSET_Y=np.format_float_positional(rng.uniform(-0.3, 0.3), unique=True, trim="-"),
        )
    else:
        variant = index % 3
        distance_min, distance_max = (
            ("1.3", "1.7"),
            ("1.7", "2.1"),
            ("2.1", "2.5"),
        )[variant]
        seed = str(166559744 + index)
        env.update(
            HEADLESS="1",
            MUJOCO_GL_BACKEND="egl",
            ROBOT_BOX_DISTANCE_MIN=distance_min,
            ROBOT_BOX_DISTANCE_MAX=distance_max,
            TARGET_HEIGHT=("0.55", "0.65", "0.75")[variant],
            SCENE_SEED=seed,
            HEIGHT_SEED=seed,
            RECORD_TAG=f"object_state_{index:06d}",
            SCENE_DIR=str(
                dataset_root
                / task
                / "scenes"
                / f"episode_{index:06d}_{os.getpid()}"
            ),
        )
    return env


def collect_task(
    task: str,
    dataset_root: Path,
    episodes_per_task: int,
    episode_steps: int,
    post_success_steps: int,
) -> None:
    target = episodes_per_task
    launcher = TASKS[task]
    task_dir = dataset_root / task
    saved_episodes = (
        _saved_episodes(task_dir, episode_steps) if task_dir.exists() else 0
    )
    run_index = _next_episode_index(task_dir) if task_dir.exists() else 0
    while saved_episodes < target:
        command = ["bash", str(REPO_ROOT / launcher)]
        if task in ("push_box", "kick_box"):
            command.append(f"object_state_{run_index:06d}")
        print(
            f"[object-state] {task}: {saved_episodes}/{target} episodes",
            flush=True,
        )
        subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=_environment(
                task,
                run_index,
                dataset_root,
                episode_steps,
                post_success_steps,
            ),
            check=True,
        )
        current_episodes = _saved_episodes(task_dir, episode_steps)
        if current_episodes <= saved_episodes:
            raise RuntimeError(f"{task} wrote no completed schema 3 episode")
        saved_episodes = current_episodes
        run_index = _next_episode_index(task_dir)
    print(
        f"[object-state] {task}: saved {saved_episodes} episodes",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect frozen I-BFM object-state episodes."
    )
    parser.add_argument("--task", choices=(*TASKS, "all"), default="all")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(os.environ.get("UFO_DATASET_ROOT", "data/object_state_v3")),
    )
    parser.add_argument("--episodes-per-task", type=int, default=30)
    parser.add_argument("--episode-steps", type=int, default=3_000)
    parser.add_argument("--post-success-steps", type=int, default=100)
    args = parser.parse_args()
    if args.episodes_per_task <= 0:
        parser.error("--episodes-per-task must be positive")
    if args.episode_steps <= 0:
        parser.error("--episode-steps must be positive")
    if args.post_success_steps < 0:
        parser.error("--post-success-steps must be non-negative")
    dataset_root = args.dataset_root
    if not dataset_root.is_absolute():
        dataset_root = REPO_ROOT / dataset_root
    dataset_root = dataset_root.resolve()
    tasks = tuple(TASKS) if args.task == "all" else (args.task,)
    for task in tasks:
        collect_task(
            task,
            dataset_root,
            args.episodes_per_task,
            args.episode_steps,
            args.post_success_steps,
        )


if __name__ == "__main__":
    main()
