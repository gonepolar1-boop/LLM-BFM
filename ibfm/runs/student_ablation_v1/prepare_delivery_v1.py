#!/usr/bin/env python3
"""Assemble the fixed S4 metrics, loss plots, and synchronized comparison videos."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(__file__).resolve().parent
EVAL = RUNS / "evaluation"
B_RESULTS = RUNS / "behavior_eval_b_v1" / "results"
Z_ROOT = RUNS / "z_diagnostic"
FITTING_ROOT = RUNS / "fitting"
OUTPUT = RUNS / "delivery_v1"
TASKS = ("push_box", "carry_box", "kick_box")
FAMILIES = ("locomotion", "recovery", "switching")
METHODS = (
    "baseline270", "depth_aug270", "counterfactual270", "feature270",
    "fb_value270", "counterfactual360", "counterfactual_fb360",
)
POLICIES = ("teacher",) + METHODS
SPLITS = ("validation", "test", "test_sensor_noise")
TASK_STEPS, TASK_FRAMES, B_STEPS, B_FRAMES, FPS = 3000, 1500, 1500, 750, 25
PANEL_W, PANEL_H, LABEL_H, HEADER_H = 432, 240, 48, 48
VIDEO_SIZE = (PANEL_W * 4, HEADER_H + 2 * (PANEL_H + LABEL_H))
VIDEO_NAMES = {"push_box": "push_box.mp4", "carry_box": "session.mp4", "kick_box": "kick_box.mp4"}
CSV_FIELDS = (
    "experiment", "task_or_family", "split", "policy", "candidate", "n",
    "task_success_rate", "ever_success_rate", "fall_rate", "mean_final_goal_distance_m",
    "mean_first_success_time_s", "first_success_count", "pooled_action_rmse",
    "mean_episode_action_rmse", "action_mae", "unseen_z_action_mse", "z_response_mse",
    "final_1s_upright_fraction", "robot_xy_displacement_m", "object_xy_displacement_m",
    "mean_recovery_after_forced_fall_s", "same_state_teacher_action_mse",
    "latent_original_action_mse", "latent_unseen_goal_action_mse", "latent_delta_action_mse",
    "latent_student_delta_l2", "latent_teacher_delta_l2", "latent_delta_cosine",
    "offline_fit_mse", "offline_fit_rmse", "offline_fit_mae", "episodes", "frames",
    "training_episode_overlap270", "fitting_scope", "checkpoint", "checkpoint_sha256",
    "source_json", "source_json_sha256",
)
SOURCES = {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def record(path, role):
    path = Path(path).resolve(strict=True)
    key = str(path)
    if key not in SOURCES:
        SOURCES[key] = {"path": key, "sha256": sha(path), "roles": []}
    if role not in SOURCES[key]["roles"]:
        SOURCES[key]["roles"].append(role)
    return {"path": key, "sha256": SOURCES[key]["sha256"]}


def write_json(path, value):
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def slug(value):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(value)).strip("_")


def read_selection():
    path = EVAL / "selection_name.json"
    data = load_json(path)
    selected = data["selected_by_method"]
    finals = load_json(RUNS / "training_final_paths.json")
    if set(finals) != set(METHODS):
        raise ValueError("training_final_paths.json must name all seven methods")
    policies = [{"policy": "teacher", "method": "teacher", "candidate": None, "checkpoint": None}]
    for method in METHODS:
        entry = selected[method]
        checkpoint = Path(entry["checkpoint"]).resolve(strict=True)
        final_checkpoint = Path(finals[method]).resolve(strict=True)
        if checkpoint != final_checkpoint:
            raise ValueError(f"{method}: selection is not its declared common-budget final checkpoint")
        policies.append({
            "policy": "student", "method": method, "candidate": entry["candidate"],
            "checkpoint": checkpoint, "checkpoint_sha256": entry["checkpoint_sha256"],
            "action_target": entry["action_target"],
        })
    record(path, "selection")
    return path.resolve(), data, policies


def training_history(policies):
    histories = {}
    for policy in policies[1:]:
        checkpoint = Path(policy["checkpoint"])
        record(checkpoint, "selected_checkpoint")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        histories[policy["method"]] = {
            "completed_epoch": int(payload["completed_epoch"]), "history": payload["history"],
        }
        del payload
    return histories


def task_metrics_path(split, task, policy):
    if policy["policy"] == "teacher":
        return EVAL / split / "teacher" / task / "metrics.json"
    return EVAL / split / slug(policy["method"]) / slug(policy["candidate"]) / task / "metrics.json"


def read_task_metrics(policies):
    rows, docs = [], {}
    source_fields = {
        "task_success_rate": "task_success_rate",
        "ever_success_rate": "ever_success_rate",
        "fall_rate": "fall_rate",
        "mean_final_goal_distance_m": "mean_final_goal_distance_m",
        "mean_episode_action_rmse": "mean_episode_action_rmse",
        "action_mae": "action_mae",
        "unseen_z_action_mse": "unseen_z_action_mse",
        "z_response_mse": "z_response_mse",
    }
    for task in TASKS:
        for split in SPLITS:
            active = policies[1:] if split == "test_sensor_noise" else policies
            for policy in active:
                path = task_metrics_path(split, task, policy)
                data = load_json(path)
                src = record(path, "task_metrics")
                cases = data["cases"]
                row = {
                    "experiment": "task", "task_or_family": task, "split": split,
                    "policy": "Teacher" if policy["policy"] == "teacher" else policy["method"],
                    "candidate": policy["candidate"], "n": int(data["n"]),
                    "mean_first_success_time_s": data["mean_completion_time_s"],
                    "first_success_count": sum(case["completion_time"] is not None for case in cases),
                    "pooled_action_rmse": data["action_rmse"],
                    "source_json": src["path"], "source_json_sha256": src["sha256"],
                }
                row.update({target: data[source] for target, source in source_fields.items()})
                rows.append(row)
                docs[(task, split, policy["method"])] = (path, data)
    return rows, docs


def read_behavior_metrics():
    rows, docs = [], {}
    fields = (
        "final_1s_upright_fraction", "robot_xy_displacement_m",
        "object_xy_displacement_m", "recovery_after_forced_fall_s",
        "same_state_teacher_action_mse",
    )
    for family in FAMILIES:
        path = B_RESULTS / f"paired_behavior_results_{family}.json"
        data = load_json(path)
        src = record(path, "behavior_metrics")
        cases = data["paired_conditions"]
        docs[family] = (path, data, cases)
        for policy in POLICIES:
            entries = [case["teacher"] if policy == "teacher" else case["methods"][policy]
                       for case in cases]
            row = {
                "experiment": "behavior_B", "task_or_family": family, "split": "B",
                "policy": "Teacher" if policy == "teacher" else policy,
                "candidate": None if policy == "teacher" else entries[0]["candidate"],
                "n": len(entries), "source_json": src["path"], "source_json_sha256": src["sha256"],
            }
            for field in fields:
                values = [entry["metrics"][field] for entry in entries if entry["metrics"][field] is not None]
                row[field] = float(np.mean(values)) if values else None
            rows.append(row)
    return rows, docs


def read_latent_metrics():
    path = Z_ROOT / "evaluate_latent_response_v1.json"
    csv_path = Z_ROOT / "evaluate_latent_response_v1.csv"
    data = load_json(path)
    src = record(path, "latent_response")
    record(csv_path, "latent_response_samples")
    rows = []
    mapping = {
        "latent_original_action_mse": "original_action_mse",
        "latent_unseen_goal_action_mse": "unseen_goal_action_mse",
        "latent_delta_action_mse": "delta_action_mse",
        "latent_student_delta_l2": "student_delta_l2",
        "latent_teacher_delta_l2": "teacher_delta_l2",
        "latent_delta_cosine": "delta_cosine",
    }
    for method in METHODS:
        result = data["methods"][method]
        for task, stats in result["tasks"].items():
            row = {
                "experiment": "latent_response", "task_or_family": task, "split": "fixed_state",
                "policy": method, "candidate": None, "n": stats["sampled_frames"],
                "source_json": src["path"], "source_json_sha256": src["sha256"],
            }
            row.update({target: stats[key]["mean"] for target, key in mapping.items()})
            rows.append(row)
    return data, rows


def read_offline_fitting(policies):
    """Read the selected checkpoints' full-270 training-set fitting results."""
    rows, results = [], {}
    for policy in policies[1:]:
        method, candidate = policy["method"], policy["candidate"]
        path = FITTING_ROOT / f"{slug(method)}_{slug(candidate)}_tasks270.json"
        data = load_json(path)
        checkpoint = Path(data["checkpoint"])
        if not checkpoint.is_absolute():
            raise ValueError(f"fitting checkpoint must be absolute: {path}")
        checkpoint = checkpoint.resolve(strict=True)
        if checkpoint != Path(policy["checkpoint"]).resolve(strict=True):
            raise ValueError(f"fitting checkpoint differs from selected final: {path}")
        checkpoint_source = record(checkpoint, "selected_checkpoint")
        if checkpoint_source["sha256"] != policy["checkpoint_sha256"]:
            raise ValueError(f"selected checkpoint SHA differs from fitting result: {path}")
        if data["action_target"] != policy["action_target"]:
            raise ValueError(f"fitting action target differs from selection: {path}")
        if data["evaluation_scope"] != "training-set fitting evaluation":
            raise ValueError(f"not a training-set fitting result: {path}")
        overlap = int(data["training_episode_overlap"])
        metrics = data["metrics"]
        if overlap != 270 or set(metrics) != {*TASKS, "overall"}:
            raise ValueError(f"expected all 270 training episodes and task metrics: {path}")
        if int(metrics["overall"]["episodes"]) != 270:
            raise ValueError(f"expected 270 episodes in overall fitting metrics: {path}")
        if sum(int(metrics[task]["episodes"]) for task in TASKS) != 270:
            raise ValueError(f"task fitting episode counts do not total 270: {path}")
        source = record(path, "offline_training_set_fitting")
        results[method] = {
            "candidate": candidate, "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_source["sha256"],
            "action_target": data["action_target"],
            "evaluation_scope": "training_set_fitting",
            "training_episode_overlap270": overlap,
            "metrics": metrics, "source_json": source,
        }
        for task in (*TASKS, "overall"):
            stats = metrics[task]
            rows.append({
                "experiment": "offline_fitting",
                "task_or_family": task,
                "split": "training_set",
                "policy": method,
                "candidate": candidate,
                "n": int(stats["episodes"]),
                "episodes": int(stats["episodes"]),
                "frames": int(stats["frames"]),
                "offline_fit_mse": stats["mse"],
                "offline_fit_rmse": stats["rmse"],
                "offline_fit_mae": stats["mae"],
                "training_episode_overlap270": overlap,
                "fitting_scope": "training_set_fitting",
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": checkpoint_source["sha256"],
                "source_json": source["path"],
                "source_json_sha256": source["sha256"],
            })
    return rows, results

def probe(path):
    reader = imageio.get_reader(str(path), format="ffmpeg")
    try:
        metadata = reader.get_meta_data()
        count = int(reader.count_frames())
        first = np.asarray(reader.get_data(0))
    finally:
        reader.close()
    return {
        "frame_count": count, "fps": float(metadata["fps"]),
        "width": int(first.shape[1]), "height": int(first.shape[0]),
    }


def trace_labels(path, steps, frames):
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != steps or steps != frames * 2:
        raise ValueError(f"CSV/video step count mismatch: {path}")
    labels = []
    for index in range(frames):
        row = rows[index * 2 + 1]
        step = int(row["step"])
        if step != index * 2 + 2:
            raise ValueError(f"frame {index} must use control step 2*i+2: {path}")
        labels.append({
            "step": step, "phase": row["phase_before"],
            "mode": row["mode"], "time": 0.02 + index / FPS,
        })
    return labels


def panel(policy, status, summary, video, trace, steps, frames, seed):
    info = probe(video)
    if info["frame_count"] != frames + 1 or abs(info["fps"] - FPS) > 0.1:
        raise ValueError(f"expected {frames + 1} source frames including initial capture at {FPS} fps: {video}")
    item = {
        "display": "Teacher" if policy == "teacher" else policy,
        "status": {k: bool(status[k]) for k in ("task_success", "ever_success", "fall")},
        "video": Path(video), "trace": Path(trace), "info": info,
        "labels": trace_labels(trace, steps, frames),
        "sources": {
            "summary": record(summary, "episode_summary"),
            "video": {**record(video, "source_video"), **info},
            "csv": {**record(trace, "rollout_csv"), "control_steps": steps,
                    "frame_alignment": "source frame i+1 uses CSV row 2*i+1/control step 2*i+2"},
        },
        "seed": int(seed),
    }
    return item


def task_video_groups(policies, docs):
    scenarios = load_json(RUNS / "scenarios.json")["scenarios"]
    groups = {}
    for task in TASKS:
        seed = int(next(r["seed"] for r in scenarios
                        if r["task"] == task and r["split"] == "test" and int(r["index"]) == 0))
        panels = []
        for policy in policies:
            _, data = docs[(task, "test", policy["method"])]
            case = next(c for c in data["cases"] if int(c["seed"]) == seed)
            summary = Path(case["summary"]).resolve()
            folder = summary.parent
            trace = folder / ("session.csv" if task == "carry_box" else "rollout.csv")
            panels.append(panel(
                policy["method"], case, summary, folder / VIDEO_NAMES[task], trace,
                TASK_STEPS, TASK_FRAMES, seed,
            ))
        groups[task] = {
            "title": f"{task} | clean test | seed {seed} | 3000 steps / 60 s",
            "frames": TASK_FRAMES, "panels": panels,
        }
    return groups


def behavior_video_groups(docs):
    groups = {}
    for family in FAMILIES:
        _, _, cases = docs[family]
        condition = next(c for c in cases if int(c["condition_index"]) == 0)
        seed = int(condition["seed"])
        entries = [("teacher", condition["teacher"])]
        entries.extend((method, condition["methods"][method]) for method in METHODS)
        panels = []
        for method, result in entries:
            video = Path(result["video_path"]).resolve()
            trace = Path(result["csv_path"]).resolve()
            summary = video.parent / "summary.evaluation.json"
            panels.append(panel(
                method, load_json(summary), summary, video, trace, B_STEPS, B_FRAMES, seed,
            ))
        groups[family] = {
            "title": f"B | {family} | seed {seed} | 1500 steps / 30 s",
            "frames": B_FRAMES, "panels": panels,
        }
    return groups


def font(size):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def frame_image(frames, panels, title, index):
    canvas = Image.new("RGB", VIDEO_SIZE, (7, 10, 16))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), title, fill="white", font=font(18))
    for i, (raw, panel_data) in enumerate(zip(frames, panels)):
        x, y = (i % 4) * PANEL_W, HEADER_H + (i // 4) * (PANEL_H + LABEL_H)
        image = Image.fromarray(np.asarray(raw).astype(np.uint8)).convert("RGB")
        canvas.paste(image.resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS), (x, y))
        label_y = y + PANEL_H
        draw.rectangle((x, label_y, x + PANEL_W, label_y + LABEL_H), fill=(8, 10, 14))
        status, label = panel_data["status"], panel_data["labels"][index]
        lines = (
            f"{panel_data['display']} final={int(status['task_success'])} "
            f"ever={int(status['ever_success'])} fall={int(status['fall'])}",
            f"phase: {label['phase']}",
            f"mode: {label['mode']}  t={label['time']:.2f}s",
        )
        for line, text in enumerate(lines):
            draw.text((x + 5, label_y + 1 + line * 15), text, fill="white", font=font(10))
    return np.asarray(canvas)


def write_video(group, output):
    panels = group["panels"]
    if len(panels) != 8 or any(p["info"]["frame_count"] != group["frames"] + 1 for p in panels):
        raise ValueError(f"expected eight equally long source videos: {output}")
    readers = [imageio.get_reader(str(p["video"]), format="ffmpeg") for p in panels]
    temp = output.with_name(output.stem + ".tmp.mp4")
    writer = None
    try:
        # The official accumulator captures step 1 once, then steps 2, 4, ..., N.
        for reader in readers:
            reader.get_next_data()
        os.environ["IMAGEIO_FFMPEG_EXE"] = imageio_ffmpeg.get_ffmpeg_exe()
        writer = imageio.get_writer(
            str(temp), format="ffmpeg", mode="I", fps=FPS, codec="libx264",
            pixelformat="yuv420p", macro_block_size=1, ffmpeg_params=["-crf", "18"],
        )
        for index in range(group["frames"]):
            writer.append_data(frame_image(
                [reader.get_next_data() for reader in readers], panels, group["title"], index,
            ))
        writer.close()
        writer = None
        info = probe(temp)
        if info["frame_count"] != group["frames"] or info["fps"] != FPS or \
                (info["width"], info["height"]) != VIDEO_SIZE:
            raise ValueError(f"output video check failed: {temp}")
        os.replace(temp, output)
    except Exception:
        if writer is not None:
            writer.close()
        if temp.exists():
            temp.unlink()
        raise
    finally:
        for reader in readers:
            reader.close()
    return {**record(output, "comparison_video"), **probe(output),
            "duration_s": group["frames"] / FPS}


def concatenate(paths, output, frames):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    listing = output.with_name(output.stem + ".concat.txt")
    temp = output.with_name(output.stem + ".tmp.mp4")
    listing.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in paths), encoding="utf-8")
    try:
        subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
             "-safe", "0", "-i", str(listing), "-c:v", "copy", "-an", str(temp)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        info = probe(temp)
        if info["frame_count"] != frames or info["fps"] != FPS:
            raise ValueError(f"concatenated frame count/fps mismatch: {temp}")
        os.replace(temp, output)
    except Exception:
        if temp.exists():
            temp.unlink()
        raise
    finally:
        listing.unlink(missing_ok=True)
    return {**record(output, "concatenated_video"), **probe(output),
            "duration_s": frames / FPS, "segments": [record(p, "video_segment") for p in paths]}


def loss_plot(histories, path):
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    for i, method in enumerate(METHODS):
        history = histories[method]["history"]
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["total_loss"] for row in history], label=method, color=colors(i))
        axes[1].plot(epochs, [row["train_mse"] for row in history], label=method, color=colors(i))
    axes[0].set(title="Training objective", ylabel="total loss")
    axes[1].set(title="Behavior cloning loss", xlabel="epoch", ylabel="train MSE")
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend(ncol=2, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def success_fall_plot(rows, path):
    by_key = {(r["task_or_family"], r["split"], r["policy"]): r for r in rows}
    labels, positions, width = ["Teacher"] + list(METHODS), np.arange(8), 0.36
    fig, axes = plt.subplots(3, 2, figsize=(17, 12), sharey=True, constrained_layout=True)
    for i, task in enumerate(TASKS):
        for j, (metric, title) in enumerate((("task_success_rate", "Final success"), ("fall_rate", "Fall"))):
            axis = axes[i, j]
            clean = [by_key[(task, "test", "Teacher")][metric]]
            clean += [by_key[(task, "test", m)][metric] for m in METHODS]
            noise = [by_key[(task, "test_sensor_noise", m)][metric] for m in METHODS]
            axis.bar(positions - width / 2, clean, width, label="clean", color="#31688e")
            axis.bar(positions[1:] + width / 2, noise, width, label="sensor noise", color="#de6b35")
            axis.set(ylim=(0, 1), ylabel="rate", title=f"{task}: {title}")
            axis.set_xticks(positions, labels, rotation=22, ha="right")
            axis.grid(axis="y", alpha=0.25)
            if i == 0 and j == 0:
                axis.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    selection_path, selection, policies = read_selection()
    histories = training_history(policies)
    fitting_rows, fitting = read_offline_fitting(policies)
    task_rows, task_docs = read_task_metrics(policies)
    b_rows, b_docs = read_behavior_metrics()
    latent_json, latent_rows = read_latent_metrics()
    task_groups = task_video_groups(policies, task_docs)
    b_groups = behavior_video_groups(b_docs)
    OUTPUT.mkdir(parents=True)

    loss_png, rates_png = OUTPUT / "training_loss_curves.png", OUTPUT / "task_clean_noise_success_fall.png"
    loss_plot(histories, loss_png)
    success_fall_plot(task_rows, rates_png)

    videos, task_parts, b_parts = {}, [], []
    for task in TASKS:
        path = OUTPUT / f"task_{task}.mp4"
        videos[f"task_{task}"] = write_video(task_groups[task], path)
        task_parts.append(path)
    videos["task_comparison"] = concatenate(
        task_parts, OUTPUT / "task_comparison.mp4", TASK_FRAMES * len(TASKS),
    )
    for family in FAMILIES:
        path = OUTPUT / f"behavior_{family}.mp4"
        videos[f"behavior_{family}"] = write_video(b_groups[family], path)
        b_parts.append(path)
    videos["behavior_comparison"] = concatenate(
        b_parts, OUTPUT / "behavior_comparison.mp4", B_FRAMES * len(FAMILIES),
    )

    panels = {
        **{f"task_{t}": [p["sources"] for p in task_groups[t]["panels"]] for t in TASKS},
        **{f"behavior_{f}": [p["sources"] for p in b_groups[f]["panels"]] for f in FAMILIES},
    }
    video_manifest = OUTPUT / "video_source_manifest.json"
    write_json(video_manifest, {
        "layout": {"columns": 4, "rows": 2, "panel_video": [PANEL_W, PANEL_H],
                   "panel_label_height": LABEL_H, "header_height": HEADER_H,
                   "output": list(VIDEO_SIZE), "fps": FPS},
        "frame_alignment": {"frame0_control_step": 2, "source_frame_zero_based": "i+1",
                            "skipped_source_initial_control_step": 1, "csv_row_zero_based": "2*i+1",
                            "view_time_s": "0.02+i/25", "phase_field": "phase_before (pre-control)"},
        "task_frames": TASK_FRAMES, "behavior_frames": B_FRAMES,
        "sources": panels, "outputs": videos,
    })
    record(video_manifest, "video_manifest")

    all_rows = task_rows + b_rows + latent_rows + fitting_rows
    csv_path = OUTPUT / "final_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    record(csv_path, "delivery_metrics_csv")

    json_path = OUTPUT / "final_metrics.json"
    write_json(json_path, {
        "selection": {"path": str(selection_path), "sha256": record(selection_path, "selection")["sha256"],
                      "selected_by_method": selection["selected_by_method"]},
        "task_metrics": task_rows, "behavior_metrics": b_rows, "latent_response": latent_json,
        "offline_fitting": {"scope": "training_set_fitting", "methods": fitting, "rows": fitting_rows},
        "training_loss_history": histories,
        "source_manifest": list(SOURCES.values()),
        "artifacts": {
            "csv": record(csv_path, "delivery_metrics_csv"),
            "loss_plot": record(loss_png, "delivery_plot"),
            "success_fall_plot": record(rates_png, "delivery_plot"),
            "video_manifest": record(video_manifest, "video_manifest"),
            "videos": videos,
        },
    })
    print(f"Metrics: {json_path}")
    print(f"CSV: {csv_path}")
    print(f"Video source manifest: {video_manifest}")


if __name__ == "__main__":
    main()
