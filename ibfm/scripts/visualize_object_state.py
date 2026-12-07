#!/usr/bin/env python3
"""Render one validated schema-3 object-state episode as a synced dashboard MP4."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from analyze_object_state import load_episode, mode_name, phase_name, read_label_mapping
from matplotlib.colors import Normalize
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS = ("push_box", "carry_box", "kick_box")
SENSORS_CONFIG = REPO_ROOT / "humanoidverse" / "config" / "sensors" / "d435i.yaml"


def _scalar(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return value.item()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def _success_text(value: Any) -> str:
    try:
        success = int(_scalar(value, -1))
    except (TypeError, ValueError, OverflowError):
        return "UNKNOWN"
    if success == 1:
        return "YES"
    if success == 0:
        return "NO"
    return "UNKNOWN"


def _next_output_path(output_dir: Path, task: str, episode_index: int) -> Path:
    stem = f"{task}_episode{episode_index:02d}_dashboard"
    candidate = output_dir / f"{stem}.mp4"
    suffix = 1
    while candidate.exists():
        candidate = output_dir / f"{stem}_{suffix:03d}.mp4"
        suffix += 1
    return candidate


def _break_at_discontinuities(values: np.ndarray, boundary_indices: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    previous = boundary_indices[boundary_indices > 0] - 1
    if previous.size:
        result[previous] = np.nan
    return result


def _break_path(values: np.ndarray, boundary_indices: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    previous = boundary_indices[boundary_indices > 0] - 1
    if previous.size:
        result[previous, :] = np.nan
    return result


def _quaternion_euler_deg(quaternions: np.ndarray, order: str) -> np.ndarray:
    q = np.asarray(quaternions, dtype=np.float64)
    if order.lower() == "xyzw":
        q = q[:, [3, 0, 1, 2]]
    elif order.lower() != "wxyz":
        raise ValueError(f"Unsupported quaternion order in episode metadata: {order!r}")
    norms = np.linalg.norm(q, axis=1)
    good = np.isfinite(q).all(axis=1) & (norms > 1e-12)
    q = q.copy()
    q[good] /= norms[good, None]
    q[~good] = np.nan
    w, x, y, z = q.T

    sin_roll = 2.0 * (w * x + y * z)
    cos_roll = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sin_roll, cos_roll)

    sin_pitch = 2.0 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sin_pitch, -1.0, 1.0))

    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(sin_yaw, cos_yaw)
    return np.rad2deg(np.column_stack((roll, pitch, yaw)))


def _unwrap_angles_by_segment(angles_deg: np.ndarray, boundary_indices: np.ndarray) -> np.ndarray:
    result = np.asarray(angles_deg, dtype=np.float64).copy()
    starts = [0, *(int(index) for index in boundary_indices if index > 0), len(result)]
    starts = sorted(set(starts))
    for start, stop in zip(starts[:-1], starts[1:]):
        if stop <= start:
            continue
        segment = result[start:stop]
        for axis in range(segment.shape[1]):
            finite = np.isfinite(segment[:, axis])
            if finite.any():
                segment[finite, axis] = np.rad2deg(np.unwrap(np.deg2rad(segment[finite, axis])))
        result[start:stop] = segment
    return result


def _check_arrays(arrays: dict[str, np.ndarray]) -> tuple[int, np.ndarray]:
    required = (
        "depth_mm",
        "physical_contact",
        "object_context",
        "robot/position",
        "object/position",
        "object/quaternion",
        "object/linear_velocity",
        "object/angular_velocity",
        "goal_position",
        "visible",
        "image_occupancy",
        "phase",
        "mode",
        "timestamp",
        "discontinuity",
    )
    missing = [name for name in required if name not in arrays]
    if missing:
        raise ValueError(f"Episode is missing required fields: {', '.join(missing)}.")
    timestamps = np.asarray(arrays["timestamp"], dtype=np.float64).reshape(-1)
    count = timestamps.size
    if count < 1 or not np.isfinite(timestamps).all():
        raise ValueError("Episode timestamps must be finite and contain at least one frame.")
    if count > 1 and np.any(np.diff(timestamps) <= 0.0):
        raise ValueError("Episode timestamps must be strictly increasing to sync the MP4.")
    return count, timestamps


def _load_sensor_depth_clip() -> tuple[float, float, int, int]:
    if not SENSORS_CONFIG.is_file():
        raise FileNotFoundError(f"Shared D435i YAML config was not found: {SENSORS_CONFIG}")
    config = OmegaConf.load(SENSORS_CONFIG)
    clip_min = float(config.depth_clip_min_m)
    clip_max = float(config.depth_clip_max_m)
    width = int(config.width)
    height = int(config.height)
    if not (math.isfinite(clip_min) and math.isfinite(clip_max) and clip_max > clip_min):
        raise ValueError("D435i YAML must provide an increasing finite depth clip range.")
    if width <= 0 or height <= 0:
        raise ValueError("D435i YAML depth dimensions must be positive.")
    return clip_min, clip_max, width, height


def _phase_mode_ticks(
    phase_values: np.ndarray,
    mode_values: np.ndarray,
    phase_names: dict[int, str],
    episode: dict[str, Any],
) -> tuple[list[int], list[str], list[int], list[str]]:
    phase_ticks = sorted(set(int(value) for value in np.unique(phase_values)))
    phase_labels = [phase_names.get(value, phase_name(episode, value)) for value in phase_ticks]
    mode_ids = sorted(set(int(value) for value in np.unique(mode_values)))
    if len(mode_ids) > 5:
        selected = np.linspace(0, len(mode_ids) - 1, 5).round().astype(int)
        mode_ticks = [mode_ids[index] for index in selected]
    else:
        mode_ticks = mode_ids
    return phase_ticks, phase_labels, mode_ticks, [str(value) for value in mode_ticks]


def render_dashboard(
    episode: dict[str, Any],
    *,
    task: str,
    episode_index: int,
    output_path: Path,
    fps: float,
    depth_clip_min: float,
    depth_clip_max: float,
    camera_width: int,
    camera_height: int,
) -> tuple[int, float]:
    arrays = episode["arrays"]
    attrs = episode["attrs"]
    count, timestamps = _check_arrays(arrays)
    depth = np.asarray(arrays["depth_mm"])
    if depth.shape[1:] != (camera_height, camera_width):
        raise ValueError(f"depth_mm shape is {depth.shape[1:]}, but the D435i YAML declares {(camera_height, camera_width)}.")

    elapsed = timestamps - timestamps[0]
    positive_intervals = np.diff(timestamps)
    terminal_interval = float(np.median(positive_intervals)) if positive_intervals.size else float(_scalar(attrs.get("control_dt"), 0.02))
    if not math.isfinite(terminal_interval) or terminal_interval <= 0.0:
        raise ValueError("Could not determine a positive terminal sample interval.")
    duration = float(elapsed[-1] + terminal_interval)
    frame_count = max(1, int(math.floor(duration * fps + 0.5)))
    output_times = np.arange(frame_count, dtype=np.float64) / fps
    sample_dt = float(np.median(positive_intervals)) if positive_intervals.size else terminal_interval
    lookup_times = output_times + max(1e-9, sample_dt * 1e-6)
    source_indices = np.searchsorted(elapsed, lookup_times, side="right") - 1
    source_indices = np.clip(source_indices, 0, count - 1)

    robot = np.asarray(arrays["robot/position"], dtype=np.float64)
    box = np.asarray(arrays["object/position"], dtype=np.float64)
    goal = np.asarray(arrays["goal_position"], dtype=np.float64)
    linear_velocity = np.asarray(arrays["object/linear_velocity"], dtype=np.float64)
    angular_velocity = np.asarray(arrays["object/angular_velocity"], dtype=np.float64)
    object_context = np.asarray(arrays["object_context"], dtype=np.float64)
    physical_contact = np.asarray(arrays["physical_contact"], dtype=np.float64)
    visible = np.asarray(arrays["visible"], dtype=np.float64).reshape(-1)
    occupancy = np.asarray(arrays["image_occupancy"], dtype=np.float64).reshape(-1)
    phase_values = np.asarray(arrays["phase"], dtype=np.int64).reshape(-1)
    mode_values = np.asarray(arrays["mode"], dtype=np.int64).reshape(-1)
    discontinuity = np.asarray(arrays["discontinuity"]).reshape(-1).astype(bool)
    boundary_indices = np.flatnonzero(discontinuity)
    boundary_times = elapsed[boundary_indices]

    quaternion_order = str(_scalar(attrs.get("quaternion_order"), "wxyz"))
    euler = _quaternion_euler_deg(arrays["object/quaternion"], quaternion_order)
    euler = _unwrap_angles_by_segment(euler, boundary_indices)

    phase_names = read_label_mapping(attrs, "phase_mapping")
    phase_ticks, phase_labels, mode_ticks, mode_labels = _phase_mode_ticks(phase_values, mode_values, phase_names, episode)

    depth_cmap = plt.get_cmap("magma").copy()
    depth_cmap.set_bad("#141922")
    depth_cmap.set_over("#ff4f70")
    success = _success_text(attrs.get("success", -1))
    episode_name = str(_scalar(attrs.get("episode_id"), f"{task}_{episode_index:06d}"))
    static_title = f"I-BFM Dataset Inspector | {task} | {episode_name} | success={success} | {count} samples | {duration:.2f}s"

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.facecolor": "#f4f6f9",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#526174",
            "axes.labelcolor": "#172033",
            "text.color": "#172033",
            "xtick.color": "#28374a",
            "ytick.color": "#28374a",
            "grid.color": "#dce3eb",
            "grid.alpha": 0.8,
            "savefig.facecolor": "#f4f6f9",
        }
    ):
        fig = plt.figure(figsize=(16, 12), dpi=110)
        gs = fig.add_gridspec(
            7,
            2,
            height_ratios=[2.4, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92],
            left=0.075,
            right=0.925,
            top=0.91,
            bottom=0.07,
            hspace=0.48,
            wspace=0.22,
        )
        fig.suptitle(static_title, fontsize=14, fontweight="bold", y=0.982)
        header = fig.text(
            0.5,
            0.946,
            "",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="semibold",
            color="#23344a",
        )

        depth_ax = fig.add_subplot(gs[0, 0])
        world_ax = fig.add_subplot(gs[0, 1])
        context_ax = fig.add_subplot(gs[1, :])
        linear_ax = fig.add_subplot(gs[2, :], sharex=context_ax)
        angular_ax = fig.add_subplot(gs[3, :], sharex=context_ax)
        world_state_ax = fig.add_subplot(gs[4, :], sharex=context_ax)
        contact_ax = fig.add_subplot(gs[5, :], sharex=context_ax)
        phase_ax = fig.add_subplot(gs[6, :], sharex=context_ax)

        raw_depth_m = depth[0].astype(np.float32) / 1000.0
        raw_depth_m[depth[0] == 0] = np.nan
        depth_artist = depth_ax.imshow(
            np.ma.masked_invalid(raw_depth_m),
            cmap=depth_cmap,
            norm=Normalize(vmin=depth_clip_min, vmax=depth_clip_max),
            interpolation="nearest",
            animated=True,
        )
        depth_ax.set_title(
            f"Raw depth preview: uint16 mm -> m; YAML clip [{depth_clip_min:.2f}, {depth_clip_max:.2f}] m",
            loc="left",
            fontweight="bold",
        )
        depth_ax.set_xlabel("Camera pixel x")
        depth_ax.set_ylabel("Camera pixel y")
        depth_ax.tick_params(length=0)
        colorbar = fig.colorbar(
            depth_artist,
            ax=depth_ax,
            fraction=0.046,
            pad=0.025,
            extend="max",
        )
        colorbar.set_label("Depth [m]")
        colorbar.ax.text(
            0.5,
            -0.09,
            "black=invalid  |  pink=>clip/saturated",
            ha="center",
            va="top",
            transform=colorbar.ax.transAxes,
            fontsize=7,
            color="#39485c",
        )

        all_xy = np.vstack((robot[:, :2], box[:, :2], goal[:, :2]))
        finite_xy = all_xy[np.isfinite(all_xy).all(axis=1)]
        if finite_xy.size:
            low = finite_xy.min(axis=0)
            high = finite_xy.max(axis=0)
            span = np.maximum(high - low, 0.5)
            margin = np.maximum(span * 0.12, 0.15)
            xlim = (low[0] - margin[0], high[0] + margin[0])
            ylim = (low[1] - margin[1], high[1] + margin[1])
        else:
            xlim, ylim = (-1.0, 1.0), (-1.0, 1.0)

        world_ax.plot(
            _break_path(robot[:, :2], boundary_indices)[:, 0],
            _break_path(robot[:, :2], boundary_indices)[:, 1],
            color="#2573d8",
            lw=1.6,
            label="Robot root",
        )
        world_ax.plot(
            _break_path(box[:, :2], boundary_indices)[:, 0],
            _break_path(box[:, :2], boundary_indices)[:, 1],
            color="#0a9a83",
            lw=1.8,
            label="Box body origin",
        )
        world_ax.plot(
            _break_path(goal[:, :2], boundary_indices)[:, 0],
            _break_path(goal[:, :2], boundary_indices)[:, 1],
            color="#e28b25",
            lw=1.2,
            ls="--",
            label="Goal position",
        )
        if boundary_indices.size:
            valid_boundaries = boundary_indices[boundary_indices < count]
            world_ax.scatter(
                robot[valid_boundaries, 0],
                robot[valid_boundaries, 1],
                marker="x",
                s=25,
                color="#9a5b10",
                zorder=4,
                label="Discontinuity sample",
            )
        world_ax.scatter([robot[0, 0]], [robot[0, 1]], marker="o", s=26, color="#2573d8", edgecolor="white", zorder=5)
        world_ax.scatter([box[0, 0]], [box[0, 1]], marker="o", s=26, color="#0a9a83", edgecolor="white", zorder=5)
        world_ax.set_title(
            "World XY [m] | box = free-joint/body origin; geom offset may apply",
            loc="left",
            fontweight="bold",
        )
        world_ax.set_xlabel("World X [m]")
        world_ax.set_ylabel("World Y [m]")
        world_ax.set_xlim(*xlim)
        world_ax.set_ylim(*ylim)
        world_ax.set_aspect("equal", adjustable="box")
        world_ax.grid(True)
        world_ax.legend(loc="upper right", ncol=2, framealpha=0.9)
        (robot_marker,) = world_ax.plot([], [], marker="o", ms=8, mec="white", mew=1.2, color="#2573d8", ls="none", animated=True)
        (box_marker,) = world_ax.plot([], [], marker="s", ms=8, mec="white", mew=1.2, color="#0a9a83", ls="none", animated=True)
        (goal_marker,) = world_ax.plot([], [], marker="*", ms=12, mec="white", mew=0.5, color="#e28b25", ls="none", animated=True)

        palette = {"x": "#d84a4a", "y": "#3d6fd1", "z": "#18956f"}
        context_lines = []
        for axis, label in enumerate(("X", "Y", "Z")):
            (line,) = context_ax.plot(
                elapsed,
                _break_at_discontinuities(object_context[:, axis], boundary_indices),
                color=palette[label.lower()],
                lw=1.45,
                label=f"Object - robot root {label}",
            )
            context_lines.append(line)
        for axis, label in enumerate(("X", "Y", "Z")):
            (line,) = context_ax.plot(
                elapsed,
                _break_at_discontinuities(object_context[:, 15 + axis], boundary_indices),
                color=palette[label.lower()],
                lw=1.25,
                ls="--",
                label=f"Goal - object {label}",
            )
            context_lines.append(line)
        context_ax.set_ylabel("Position [m]")
        context_ax.set_title(
            "Context XYZ in robot-root frame | object - root and goal - object",
            loc="left",
        )
        context_ax.legend(ncol=6, loc="upper left", framealpha=0.85)
        context_ax.grid(True)

        linear_lines = []
        for axis, label in enumerate(("X", "Y", "Z")):
            (line,) = linear_ax.plot(
                elapsed,
                _break_at_discontinuities(linear_velocity[:, axis], boundary_indices),
                color=palette[label.lower()],
                lw=1.35,
                label=f"World {label}",
            )
            linear_lines.append(line)
        linear_ax.set_ylabel("m/s")
        linear_ax.set_title("Object body-origin linear velocity | world frame", loc="left")
        linear_ax.legend(ncol=3, loc="upper left", framealpha=0.85)
        linear_ax.grid(True)

        angular_lines = []
        for axis, label in enumerate(("X", "Y", "Z")):
            (line,) = angular_ax.plot(
                elapsed,
                _break_at_discontinuities(angular_velocity[:, axis], boundary_indices),
                color=palette[label.lower()],
                lw=1.35,
                label=f"World {label}",
            )
            angular_lines.append(line)
        angular_ax.set_ylabel("rad/s")
        angular_ax.set_title("Object angular velocity | world frame", loc="left")
        angular_ax.legend(ncol=3, loc="upper left", framealpha=0.85)
        angular_ax.grid(True)

        (height_line,) = world_state_ax.plot(
            elapsed,
            _break_at_discontinuities(box[:, 2], boundary_indices),
            color="#0a9a83",
            lw=1.5,
            label="World Z",
        )
        world_state_ax.set_ylabel("Height [m]", color="#0a7767")
        world_state_ax.tick_params(axis="y", labelcolor="#0a7767")
        world_state_ax.set_title(
            "Object body-origin world height and quaternion-derived Euler orientation",
            loc="left",
        )
        world_state_ax.grid(True)
        orientation_ax = world_state_ax.twinx()
        orientation_lines = []
        for axis, label in enumerate(("Roll", "Pitch", "Yaw")):
            (line,) = orientation_ax.plot(
                elapsed,
                _break_at_discontinuities(euler[:, axis], boundary_indices),
                color=("#b047ad", "#d17c21", "#4354b7")[axis],
                lw=1.05,
                label=label,
            )
            orientation_lines.append(line)
        orientation_ax.set_ylabel("Euler [deg]", color="#614078")
        orientation_ax.tick_params(axis="y", labelcolor="#614078")
        combined_lines = [height_line, *orientation_lines]
        world_state_ax.legend(
            combined_lines,
            [line.get_label() for line in combined_lines],
            ncol=4,
            loc="upper left",
            framealpha=0.85,
        )

        contact_left_lines = []
        contact_left_labels = (
            ("Left physical contact", physical_contact[:, 0], "#2573d8"),
            ("Right physical contact", physical_contact[:, 1], "#e56d38"),
            ("Box visible", visible, "#6b4cb5"),
        )
        for label, series, color in contact_left_labels:
            (line,) = contact_ax.step(
                elapsed,
                _break_at_discontinuities(series, boundary_indices),
                where="post",
                color=color,
                lw=1.35,
                label=label,
            )
            contact_left_lines.append(line)
        contact_ax.set_ylim(-0.08, 1.12)
        contact_ax.set_yticks((0, 1))
        contact_ax.set_ylabel("Contact / visible")
        contact_ax.set_title(
            "Stored physical hand contacts | visibility and pixel occupancy",
            loc="left",
        )
        contact_ax.grid(True)
        occupancy_ax = contact_ax.twinx()
        occupancy_percent = np.clip(occupancy * 100.0, 0.0, 100.0)
        (occupancy_line,) = occupancy_ax.plot(
            elapsed,
            _break_at_discontinuities(occupancy_percent, boundary_indices),
            color="#15937d",
            lw=1.15,
            label="Image occupancy [%]",
        )
        occupancy_ax.set_ylim(0.0, max(1.0, float(np.nanmax(occupancy_percent)) * 1.15))
        occupancy_ax.set_ylabel("Occupancy [%]", color="#0a7767")
        occupancy_ax.tick_params(axis="y", labelcolor="#0a7767")
        contact_ax.legend(
            [*contact_left_lines, occupancy_line],
            [line.get_label() for line in (*contact_left_lines, occupancy_line)],
            ncol=4,
            loc="upper left",
            framealpha=0.85,
        )

        (phase_line,) = phase_ax.step(
            elapsed,
            _break_at_discontinuities(phase_values, boundary_indices),
            where="post",
            color="#6746aa",
            lw=1.35,
            label="Phase",
        )
        phase_ax.set_yticks(phase_ticks)
        phase_ax.set_yticklabels(phase_labels)
        phase_ax.tick_params(axis="y", labelcolor="#6746aa")
        phase_ax.set_ylabel("Phase")
        phase_ax.set_title(
            "Per-episode phase mapping; mode ID track (decoded in the frame header)",
            loc="left",
        )
        phase_ax.grid(True)
        mode_ax = phase_ax.twinx()
        (mode_line,) = mode_ax.step(
            elapsed,
            _break_at_discontinuities(mode_values, boundary_indices),
            where="post",
            color="#d1781d",
            lw=1.25,
            ls="--",
            label="Mode",
        )
        mode_ax.set_yticks(mode_ticks)
        mode_ax.set_yticklabels(mode_labels)
        mode_ax.tick_params(axis="y", labelcolor="#a65e12")
        mode_ax.set_ylabel("Mode ID", color="#a65e12")
        phase_ax.legend(
            [phase_line, mode_line],
            [phase_line.get_label(), mode_line.get_label()],
            loc="upper left",
            framealpha=0.85,
        )

        time_axes = (
            context_ax,
            linear_ax,
            angular_ax,
            world_state_ax,
            orientation_ax,
            contact_ax,
            occupancy_ax,
            phase_ax,
            mode_ax,
        )
        for ax in time_axes:
            ax.set_xlim(0.0, duration)
            ax.margins(x=0)
        for ax in (
            context_ax,
            linear_ax,
            angular_ax,
            world_state_ax,
            contact_ax,
            phase_ax,
        ):
            ax.tick_params(axis="x", labelbottom=False)
        phase_ax.set_xlabel("Elapsed time from HDF5 timestamps [s]")
        phase_ax.tick_params(axis="x", labelbottom=True)

        for ax in (context_ax, linear_ax, angular_ax, world_state_ax, contact_ax, phase_ax):
            if boundary_times.size:
                ax.vlines(
                    boundary_times,
                    0.0,
                    1.0,
                    transform=ax.get_xaxis_transform(),
                    color="#b57418",
                    lw=0.75,
                    alpha=0.65,
                    zorder=0,
                )
        if boundary_times.size:
            fig.text(
                0.08,
                0.052,
                f"Discontinuities: {boundary_indices.size} sample boundaries; paths and traces break before each boundary.",
                ha="left",
                va="center",
                fontsize=8,
                color="#815712",
            )

        cursor_lines = []
        for ax in (context_ax, linear_ax, angular_ax, world_state_ax, contact_ax, phase_ax):
            cursor_lines.append(ax.axvline(0.0, color="#19283c", lw=1.0, alpha=0.9, animated=True, zorder=10))
        for ax in (orientation_ax, occupancy_ax, mode_ax):
            cursor_lines.append(ax.axvline(0.0, color="#19283c", lw=1.0, alpha=0.9, animated=True, zorder=10))
        depth_cmap.set_under("#141922")
        initial_invalid = depth[0] == 0
        initial_depth = depth[0].astype(np.float32) / 1000.0
        initial_depth[initial_invalid] = np.nan
        depth_artist.set_data(np.ma.masked_invalid(initial_depth))
        dynamic_artists = [
            depth_artist,
            robot_marker,
            box_marker,
            goal_marker,
            *cursor_lines,
            header,
        ]

        fig.canvas.draw()
        background = fig.canvas.copy_from_bbox(fig.bbox)
        writer = None
        written = 0
        try:
            writer = imageio.get_writer(
                str(output_path),
                fps=float(fps),
                codec="libx264",
                macro_block_size=1,
                ffmpeg_params=["-crf", "18", "-movflags", "+faststart"],
            )
            for frame_index, (time_value, sample_index) in enumerate(zip(output_times, source_indices)):
                sample_index = int(sample_index)
                relative_time = float(time_value)
                depth_frame = depth[sample_index].astype(np.float32) / 1000.0
                depth_frame[depth[sample_index] == 0] = np.nan
                depth_artist.set_data(np.ma.masked_invalid(depth_frame))

                robot_marker.set_data([robot[sample_index, 0]], [robot[sample_index, 1]])
                box_marker.set_data([box[sample_index, 0]], [box[sample_index, 1]])
                goal_marker.set_data([goal[sample_index, 0]], [goal[sample_index, 1]])
                for cursor in cursor_lines:
                    cursor.set_xdata([relative_time, relative_time])

                current_phase = phase_name(episode, int(phase_values[sample_index]))
                current_mode_id = int(mode_values[sample_index])
                current_mode = mode_name(episode, current_mode_id)
                header.set_text(
                    f"t={relative_time:.3f} s  |  sample/step={sample_index + 1}/{count} "
                    f"| phase={current_phase}\nmode={current_mode_id}: {current_mode}"
                )

                fig.canvas.restore_region(background)
                for artist in dynamic_artists:
                    if artist.axes is None:
                        fig.draw_artist(artist)
                    else:
                        artist.axes.draw_artist(artist)
                fig.canvas.blit(fig.bbox)
                rgb = np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[..., :3])
                writer.append_data(rgb)
                written += 1
        finally:
            if writer is not None:
                writer.close()
            plt.close(fig)
        return written, duration


def main() -> None:
    parser = argparse.ArgumentParser(description="Render one closed schema-3 object-state episode as a synchronized dashboard MP4.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/object_state_v3"))
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--episode-index", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/object_state_g14"))
    parser.add_argument("--fps", type=float, default=50.0)
    args = parser.parse_args()
    if args.episode_index < 0:
        parser.error("--episode-index must be nonnegative")
    if not math.isfinite(args.fps) or args.fps <= 0.0:
        parser.error("--fps must be positive and finite")

    dataset_root = args.dataset_root
    if not dataset_root.is_absolute():
        dataset_root = REPO_ROOT / dataset_root
    dataset_root = dataset_root.resolve()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir = output_dir.resolve()

    source_path = dataset_root / args.task / f"episode_{args.episode_index:06d}.h5"
    episode = load_episode(source_path)
    status = str(episode.get("status", "corrupt"))
    if status != "valid":
        details = "; ".join(str(item) for item in episode.get("diagnostics", []))
        raise SystemExit(f"Episode {source_path} is {status}; only complete valid schema-3 episodes can be visualized. {details}")
    if str(episode.get("task", args.task)) != args.task:
        raise SystemExit(f"Requested task {args.task!r}, but episode metadata says {episode.get('task')!r}.")

    depth_clip_min, depth_clip_max, camera_width, camera_height = _load_sensor_depth_clip()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = _next_output_path(output_dir, args.task, args.episode_index)
    try:
        frame_count, duration = render_dashboard(
            episode,
            task=args.task,
            episode_index=args.episode_index,
            output_path=output_path,
            fps=args.fps,
            depth_clip_min=depth_clip_min,
            depth_clip_max=depth_clip_max,
            camera_width=camera_width,
            camera_height=camera_height,
        )
    except Exception:
        if output_path.exists():
            output_path.unlink()
        raise
    print(f"Dashboard: {output_path}")
    print(f"Frames: {frame_count}")
    print(f"FPS: {args.fps:g}")
    print(f"Timestamp duration: {duration:.6f} s")
    print(f"MP4 frame span: {frame_count / args.fps:.6f} s at {args.fps:g} fps")


if __name__ == "__main__":
    main()
