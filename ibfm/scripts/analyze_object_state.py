#!/usr/bin/env python3
"""Read-only G1.4 schema-3 episode analysis and publication-style figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

try:
    from scripts.collect_object_state import NORMAL_TERMINATION_REASONS, SCHEMA3_SHAPES
except ModuleNotFoundError:
    from collect_object_state import NORMAL_TERMINATION_REASONS, SCHEMA3_SHAPES

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS = ("push_box", "carry_box", "kick_box")
DEFAULT_DATASET_ROOT = Path("data/object_state_v3")
DEFAULT_OUTPUT_DIR = Path("data/object_state_g14")
SPLIT_SEED = 4728
SPLIT_RATIOS = (0.8, 0.1, 0.1)
PCA_TASK_CAP = 3000
PCA_EPISODE_CAP = 128
TRAJECTORY_CAP = 600
DEPTH_ZERO = 0
DEPTH_SATURATED = 65535
DISC_BITS = 1 | 2 | 4

EXPECTED_DTYPES = {
    "state": "float32",
    "last_action": "float32",
    "history_actor": "float32",
    "privileged_self": "float32",
    "object_context": "float32",
    "policy_state_context": "float32",
    "policy_privileged_context": "float32",
    "depth_mm": "uint16",
    "physical_contact": "uint8",
    "discontinuity": "uint8",
    "discontinuity_kind": "uint8",
    "actions/z": "float32",
    "actions/actor_prompt": "float32",
    "actions/raw_action": "float32",
    "actions/current_action": "float32",
    "actions/q_target": "float32",
    "robot/position": "float64",
    "robot/quaternion": "float64",
    "object/position": "float64",
    "object/quaternion": "float64",
    "object/linear_velocity": "float64",
    "object/angular_velocity": "float64",
    "goal_position": "float64",
    "visible_pixels": "int64",
    "visible": "bool",
    "image_occupancy": "float64",
    "phase": "int16",
    "mode": "int16",
    "timestamp": "float64",
    "terminated": "uint8",
    "truncated": "uint8",
}
CONTEXT_NAMES = (
    "object_position_base_local_x_m",
    "object_position_base_local_y_m",
    "object_position_base_local_z_m",
    "relative_orientation_6d_x_axis_x",
    "relative_orientation_6d_x_axis_y",
    "relative_orientation_6d_x_axis_z",
    "relative_orientation_6d_z_axis_x",
    "relative_orientation_6d_z_axis_y",
    "relative_orientation_6d_z_axis_z",
    "object_linear_velocity_base_local_x_m_s",
    "object_linear_velocity_base_local_y_m_s",
    "object_linear_velocity_base_local_z_m_s",
    "object_angular_velocity_base_local_x_rad_s",
    "object_angular_velocity_base_local_y_rad_s",
    "object_angular_velocity_base_local_z_rad_s",
    "target_minus_object_base_local_x_m",
    "target_minus_object_base_local_y_m",
    "target_minus_object_base_local_z_m",
    "hand_box_contact_observation_left",
    "hand_box_contact_observation_right",
    "left_hand_contact_point_base_local_x_m",
    "left_hand_contact_point_base_local_y_m",
    "left_hand_contact_point_base_local_z_m",
    "right_hand_contact_point_base_local_x_m",
    "right_hand_contact_point_base_local_y_m",
    "right_hand_contact_point_base_local_z_m",
    "left_hand_contact_point_minus_object_base_local_x_m",
    "left_hand_contact_point_minus_object_base_local_y_m",
    "left_hand_contact_point_minus_object_base_local_z_m",
    "right_hand_contact_point_minus_object_base_local_x_m",
    "right_hand_contact_point_minus_object_base_local_y_m",
    "right_hand_contact_point_minus_object_base_local_z_m",
    "object_present",
    "task_id_defaulted_to_object_present",
)
CTX = ("object_context", "policy_state_context", "policy_privileged_context")
CTX_PAIRS = (
    ("policy_state_minus_raw", "policy_state_context", "object_context"),
    ("policy_privileged_minus_raw", "policy_privileged_context", "object_context"),
    ("policy_privileged_minus_policy_state", "policy_privileged_context", "policy_state_context"),
)
COLORS = {"push_box": "#3568a8", "carry_box": "#d47b22", "kick_box": "#3c8b68"}
METRICS = ("visible", "pixels", "occupancy", "weight", "left", "right", "bilateral", "object_z", "goal_z", "goal_dist")


def _plain(x: Any) -> Any:
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    if isinstance(x, np.ndarray):
        return [_plain(v) for v in x.tolist()]
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def _json(x: Any) -> str:
    return json.dumps(_plain(x), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _text(x: Any, default: str = "") -> str:
    y = _plain(x)
    return default if y is None else str(y)


def _int(attrs: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(attrs.get(key, default))
    except (TypeError, ValueError, OverflowError):
        return default


def _float(attrs: dict[str, Any], key: str) -> float | None:
    try:
        value = float(attrs[key])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def read_label_mapping(attrs: dict[str, Any], key: str) -> dict[int, str]:
    """Decode per-episode mapping JSON from encoded integer labels to source names."""
    try:
        raw = json.loads(_text(attrs.get(key, "{}"), "{}"))
    except (ValueError, TypeError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    result = {}
    for k, v in raw.items():
        try:
            result[int(k)] = str(v)
        except (ValueError, TypeError, OverflowError):
            pass
    return result


def phase_name(episode: dict[str, Any], value: Any) -> str:
    try:
        key = int(value)
    except (TypeError, ValueError, OverflowError):
        return f"unknown_{value}"
    return episode.get("phase_names", {}).get(key, f"unknown_{key}")


def mode_name(episode: dict[str, Any], value: Any) -> str:
    try:
        key = int(value)
    except (TypeError, ValueError, OverflowError):
        return f"unknown_{value}"
    return episode.get("mode_names", {}).get(key, f"unknown_{key}")


def _is_lock_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        term in msg for term in ("unable to lock", "resource temporarily unavailable", "already open for read/write", "file locking")
    )


def discover_episodes(dataset_root: str | Path) -> list[Path]:
    root = Path(dataset_root)
    return sorted(
        (p for task in TASKS if (root / task).is_dir() for p in (root / task).glob("episode_*.h5")),
        key=lambda p: (p.parent.name, p.name),
    )


def load_episode(path: str | Path, *, episode_steps: int = 3000, load_arrays: bool = True) -> dict[str, Any]:
    """Read one closed episode in read-only mode; load_arrays=False is metadata-only."""
    path = Path(path)
    result = {
        "path": path,
        "task": path.parent.name,
        "status": "corrupt",
        "diagnostics": [],
        "integrity_errors": [],
        "quality_issues": [],
        "quality_ok": None,
        "contract_ok": False,
        "attrs": {},
        "arrays": {},
        "dataset_info": [],
        "phase_names": {},
        "mode_names": {},
    }
    try:
        with h5py.File(path, "r") as f:
            raw_attrs = {k: v for k, v in f.attrs.items()}
            attrs = {k: _plain(v) for k, v in raw_attrs.items()}
            result["attrs"] = attrs
            result["task"] = _text(attrs.get("task"), path.parent.name)
            result["phase_names"] = read_label_mapping(attrs, "phase_mapping")
            result["mode_names"] = read_label_mapping(attrs, "mode_mapping")
            datasets = {}
            f.visititems(lambda n, o: datasets.__setitem__(n, o) if isinstance(o, h5py.Dataset) else None)
            info = []
            for name, ds in datasets.items():
                shape = tuple(int(v) for v in ds.shape)
                dtype = np.dtype(ds.dtype)
                count = int(np.prod(shape, dtype=np.int64)) if shape else 1
                try:
                    allocated = int(ds.id.get_storage_size())
                except (AttributeError, RuntimeError, OSError):
                    allocated = 0
                info.append(
                    {
                        "name": name,
                        "shape": shape,
                        "dtype": dtype.name,
                        "logical_bytes": int(count * dtype.itemsize),
                        "allocated_bytes": allocated,
                    }
                )
            result["dataset_info"] = info
            errors = []
            version, finalized, reason, n = (
                _int(attrs, "schema_version", -1),
                _int(attrs, "finalized", 0),
                _text(attrs.get("termination_reason")),
                _int(attrs, "num_steps", 0),
            )
            if version != 3:
                errors.append(f"schema_version={version}; expected 3")
            for key in ("finalized", "termination_reason", "num_steps"):
                if key not in attrs:
                    errors.append(f"missing attribute {key}")
            if n <= 0:
                errors.append(f"num_steps={n}; expected positive")
            if n > episode_steps:
                errors.append(f"num_steps={n}; exceeds episode_steps={episode_steps}")
            if not datasets:
                errors.append("no datasets")
            by_name = {x["name"]: x for x in info}
            for item in info:
                shape = item["shape"]
                if not shape or shape[0] != n:
                    errors.append(f"dataset {item['name']} time length does not equal num_steps")
            for key, tail in SCHEMA3_SHAPES.items():
                item = by_name.get(key)
                if item is None:
                    errors.append(f"missing dataset {key}")
                elif tuple(item["shape"][1:]) != tuple(tail):
                    errors.append(f"dataset {key} tail shape {item['shape'][1:]}; expected {tuple(tail)}")
            incomplete = finalized != 1 or reason not in NORMAL_TERMINATION_REASONS or n <= 0
            status = "corrupt" if version != 3 else ("incomplete" if incomplete else ("corrupt" if errors else "valid"))
            result.update({"status": status, "integrity_errors": errors, "diagnostics": list(errors), "contract_ok": status == "valid"})
            if result["task"] != path.parent.name and status == "valid":
                result["quality_issues"].append("task attribute differs from parent folder")
            if status == "valid" and load_arrays:
                arrays = {k: ds[...] for k, ds in datasets.items()}
                result["arrays"] = arrays
                for name, a in arrays.items():
                    expected = EXPECTED_DTYPES.get(name)
                    if expected and np.dtype(a.dtype).name != expected:
                        result["quality_issues"].append(f"{name} dtype {np.dtype(a.dtype).name}; expected {expected}")
                    if np.asarray(a).dtype.kind in "fc":
                        bad = int(a.size - np.count_nonzero(np.isfinite(a)))
                        if bad:
                            result["quality_issues"].append(f"{name} nonfinite_count={bad}")
                result["quality_ok"] = not result["quality_issues"]
            elif status == "valid":
                result["quality_ok"] = None
            for key, value in raw_attrs.items():
                a = np.asarray(value)
                if a.dtype.kind in "fc" and a.size and np.any(~np.isfinite(a)):
                    result["quality_issues"].append(f"attribute {key} has nonfinite values")
            if result["quality_ok"] is not None:
                result["quality_ok"] = not result["quality_issues"]
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        result["status"] = "incomplete" if _is_lock_error(exc) else "corrupt"
        result["diagnostics"] = [f"HDF5 read failed: {type(exc).__name__}: {exc}"]
        result["integrity_errors"] = list(result["diagnostics"])
    return result


def _finite(x: Any) -> tuple[np.ndarray, int]:
    a = np.asarray(x)
    if a.dtype.kind not in "fc":
        return a.reshape(-1), 0
    m = np.isfinite(a)
    return a[m].astype(np.float64, copy=False), int(a.size - np.count_nonzero(m))


def stats(x: Any) -> dict[str, Any]:
    a, bad = _finite(x)
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    result = {"count": int(len(a)), "nonfinite_count": bad}
    keys = ("mean", "std", "min", "p25", "median", "p75", "p90", "p95", "max")
    if not len(a):
        result.update({k: None for k in keys})
        return result
    q = np.quantile(a, [0.25, 0.5, 0.75, 0.9, 0.95])
    result.update(
        {
            "mean": float(a.mean()),
            "std": float(a.std()),
            "min": float(a.min()),
            "p25": float(q[0]),
            "median": float(q[1]),
            "p75": float(q[2]),
            "p90": float(q[3]),
            "p95": float(q[4]),
            "max": float(a.max()),
        }
    )
    return result


def _prefixed(prefix: str, x: Any) -> dict[str, Any]:
    return {f"{prefix}_{k}": v for k, v in stats(x).items()}


def _rate(x: Any) -> float | None:
    a, _ = _finite(x)
    return float(np.mean(a)) if a.size else None


def _weighted_rate(x: Any, w: Any) -> float | None:
    x = np.asarray(x, dtype=bool).reshape(-1)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    ok = np.isfinite(w) & (w > 0)
    return float(np.sum(w[ok & x]) / np.sum(w[ok])) if x.size == w.size and np.any(ok) else None


def _time_weights(ts: np.ndarray, control: float | None) -> tuple[np.ndarray, dict[str, Any]]:
    ts = np.asarray(ts, dtype=np.float64).reshape(-1)
    w = np.full(len(ts), np.nan)
    finite = np.isfinite(ts)
    diffs = np.diff(ts)
    positive = diffs[np.isfinite(diffs) & (diffs > 0)]
    median = float(np.median(positive)) if positive.size else None
    ref, source = (
        (float(control), "control_dt_attribute")
        if control is not None and control > 0
        else (median, "median_positive_timestamp_difference")
    )
    threshold = 3 * ref if ref is not None else None
    nonpositive = missing = large = 0
    for i, d in enumerate(diffs):
        if not finite[i] or not finite[i + 1]:
            missing += 1
        elif d <= 0:
            nonpositive += 1
        elif threshold is not None and d > threshold:
            large += 1
        else:
            w[i] = d
    if len(ts) and ref is not None:
        w[-1] = ref
    span = float(ts[-1] - ts[0]) if len(ts) > 1 and finite[0] and finite[-1] else (0.0 if len(ts) == 1 and finite[0] else None)
    return w, {
        "diffs": diffs,
        "ref_dt": ref,
        "dt_source": source,
        "gap_threshold": threshold,
        "timestamp_span_s": span,
        "nonfinite": int(len(ts) - finite.sum()),
        "nonpositive": nonpositive,
        "large_gap": large,
        "missing": missing,
        "valid_intervals": int(np.isfinite(w[:-1]).sum()),
        "positive_dt_median": median,
        "positive_dt_p95": float(np.quantile(positive, 0.95)) if positive.size else None,
        "positive_dt_max": float(positive.max()) if positive.size else None,
        "duration_s": float(np.sum(w[np.isfinite(w) & (w > 0)])) if np.any(np.isfinite(w) & (w > 0)) else None,
    }


def _anomaly(
    rows: list[dict[str, Any]], ep: str, task: str, severity: str, code: str, field: str, count: Any = "", details: Any = ""
) -> None:
    rows.append(
        {
            "episode": ep,
            "task": task,
            "severity": severity,
            "code": code,
            "field": field,
            "count": count,
            "details": details if isinstance(details, str) else _json(details),
        }
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields and path.name == "anomalies.csv":
        fields = ["episode", "task", "severity", "code", "field", "count", "details"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: (_json(v) if isinstance(v, (dict, list, tuple)) else ("" if v is None else _plain(v))) for k, v in row.items()})


def _base_row(rec: dict[str, Any], root: Path) -> dict[str, Any]:
    p = Path(rec["path"])
    attrs = rec.get("attrs", {})
    try:
        rel = p.relative_to(root).as_posix()
    except ValueError:
        rel = p.as_posix()
    try:
        success = int(attrs.get("success", -1))
    except (ValueError, TypeError, OverflowError):
        success = -1
    if success not in (-1, 0, 1):
        success = -1
    return {
        "episode": rel,
        "task": rec.get("task", p.parent.name),
        "file_name": p.name,
        "status": rec["status"],
        "structural_valid": rec["status"] == "valid",
        "quality_ok": rec.get("quality_ok"),
        "split_eligible": rec["status"] == "valid" and rec.get("quality_ok") is True,
        "integrity_errors_json": _json(rec.get("integrity_errors", [])),
        "diagnostics_json": _json(rec.get("diagnostics", [])),
        "quality_issues_json": _json(rec.get("quality_issues", [])),
        "schema_version": attrs.get("schema_version"),
        "finalized": attrs.get("finalized"),
        "termination_reason": attrs.get("termination_reason"),
        "success": success,
        "success_label": "success" if success == 1 else "failure" if success == 0 else "unknown",
        "ever_completed": attrs.get("ever_completed"),
        "num_steps": attrs.get("num_steps"),
        "configured_initial_distance_m": attrs.get("configured_initial_distance"),
        "recorded_initial_distance_xy_m": attrs.get("initial_distance"),
        "initial_box_position": attrs.get("initial_box_position"),
        "initial_robot_position": attrs.get("initial_robot_position"),
        "initial_goal_position_attr": attrs.get("goal_position"),
        "box_size_m": attrs.get("box_size"),
        "box_mass_kg": attrs.get("box_mass"),
        "seed": attrs.get("seed"),
        "seed_known": attrs.get("seed_known"),
        "control_dt_s": attrs.get("control_dt"),
        "physics_dt_s": attrs.get("physics_dt"),
        "phase_mapping_json": attrs.get("phase_mapping"),
        "mode_mapping_json": attrs.get("mode_mapping"),
        "discontinuity_kind_mapping_json": attrs.get("discontinuity_kind_mapping"),
        "physical_contact_source": attrs.get("physical_contact_source"),
        "physical_contact_order": attrs.get("physical_contact_order"),
        "depth_unit": attrs.get("depth_unit"),
        "depth_processing": attrs.get("depth_processing"),
        "depth_invalid_encoding": attrs.get("depth_invalid_encoding"),
        "initial_conditions_json": attrs.get("initial_conditions_json"),
        "scene_parameters_json": attrs.get("scene_parameters_json"),
        "attrs_json": _json(attrs),
        "hdf5_file_bytes": int(p.stat().st_size) if p.exists() else None,
        "filesystem_allocated_bytes": int(p.stat().st_blocks * 512) if p.exists() else None,
    }


def _array_diags(rec: dict[str, Any], ep: str, task: str, anomalies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for info in rec["dataset_info"]:
        name, dtype = info["name"], info["dtype"]
        a = rec["arrays"].get(name)
        expected = EXPECTED_DTYPES.get(name, "")
        row = {
            "episode": ep,
            "task": task,
            "dataset": name,
            "shape_json": _json(info["shape"]),
            "dtype": dtype,
            "expected_dtype": expected,
            "element_count": int(np.prod(info["shape"], dtype=np.int64)) if info["shape"] else 1,
            "logical_bytes": info["logical_bytes"],
            "allocated_bytes": info["allocated_bytes"],
            "nan_count": 0,
            "positive_inf_count": 0,
            "negative_inf_count": 0,
            "finite_min": None,
            "finite_max": None,
        }
        if a is not None and np.asarray(a).dtype.kind in "fc":
            a = np.asarray(a)
            counts = (int(np.isnan(a).sum()), int(np.isposinf(a).sum()), int(np.isneginf(a).sum()))
            row.update(dict(zip(("nan_count", "positive_inf_count", "negative_inf_count"), counts)))
            f = a[np.isfinite(a)]
            if f.size:
                row.update({"finite_min": float(f.min()), "finite_max": float(f.max())})
            if sum(counts):
                _anomaly(
                    anomalies,
                    ep,
                    task,
                    "error",
                    "nonfinite_array",
                    name,
                    sum(counts),
                    dict(zip(("nan", "positive_inf", "negative_inf"), counts)),
                )
        if expected and dtype != expected:
            _anomaly(anomalies, ep, task, "error", "dtype_mismatch", name, details={"actual": dtype, "expected": expected})
        rows.append(row)
    return rows


def _append_group(store, key, ep, idx, vis, pixels, occ, w, contacts, objz, goalz, dist):
    if not len(idx):
        return
    g = store.setdefault(
        key,
        {
            "episodes": [],
            "visible": [],
            "pixels": [],
            "occupancy": [],
            "weight": [],
            "left": [],
            "right": [],
            "bilateral": [],
            "object_z": [],
            "goal_z": [],
            "goal_dist": [],
        },
    )
    g["episodes"].append(ep)
    for name, value in (
        ("visible", vis[idx].astype(float)),
        ("pixels", pixels[idx]),
        ("occupancy", occ[idx]),
        ("weight", w[idx]),
        ("left", contacts[idx, 0]),
        ("right", contacts[idx, 1]),
        ("bilateral", np.all(contacts[idx] > 0, axis=1).astype(float)),
        ("object_z", objz[idx]),
        ("goal_z", goalz[idx]),
        ("goal_dist", dist[idx]),
    ):
        g[name].append(np.asarray(value))


def _cat(g, key):
    return np.concatenate(g[key]) if g.get(key) else np.asarray([], dtype=np.float64)


def _group_summary(key, g):
    dim, task, label = key
    vis, pix, occ, w = (_cat(g, x) for x in ("visible", "pixels", "occupancy", "weight"))
    contacts = [_cat(g, x) for x in ("left", "right", "bilateral")]
    row = {
        "task": task,
        "phase": label if dim == "phase" else "",
        "mode": label if dim == "mode" else "",
        "episode_count": len(set(g["episodes"])),
        "frame_count": len(vis),
        "duration_s": float(np.sum(w[np.isfinite(w) & (w > 0)])) if len(w) else 0.0,
        "visible_rate_frames": _rate(vis),
        "visible_rate_time": _weighted_rate(vis, w),
        "left_physical_contact_rate": _rate(contacts[0]),
        "right_physical_contact_rate": _rate(contacts[1]),
        "bilateral_physical_contact_rate": _rate(contacts[2]),
    }
    for prefix, values in (
        ("occupancy", occ),
        ("visible_pixels", pix),
        ("object_height_m", _cat(g, "object_z")),
        ("goal_height_m", _cat(g, "goal_z")),
        ("goal_distance_xy_m", _cat(g, "goal_dist")),
    ):
        row.update(_prefixed(prefix, values))
    return row


def _edge_reason(i, phases, disc, kind, diffs, threshold, split_phase):
    if i <= 0:
        return "episode_start"
    if int(kind[i]) or bool(disc[i]):
        return "discontinuity"
    d = float(diffs[i - 1])
    if not math.isfinite(d) or d <= 0 or (threshold is not None and d > threshold):
        return "timestamp_gap"
    if split_phase and phases[i] != phases[i - 1]:
        return "phase_boundary"
    return ""


def _occlusion_runs(ep, task, phases, names, ts, w, visible, disc, kind, timing, phase_split):
    rows = []
    n = len(visible)
    i = 0
    while i < n:
        if visible[i]:
            i += 1
            continue
        start = i
        left = "episode_start" if i == 0 else _edge_reason(i, phases, disc, kind, timing["diffs"], timing["gap_threshold"], phase_split)
        if not left:
            left = "visible_to_invisible" if visible[i - 1] else "continued_invisible"
        i += 1
        while i < n and not visible[i]:
            boundary = _edge_reason(i, phases, disc, kind, timing["diffs"], timing["gap_threshold"], phase_split)
            if boundary and (phase_split or boundary in ("discontinuity", "timestamp_gap")):
                break
            i += 1
        end = i - 1
        if end == n - 1:
            right = "episode_end"
        elif visible[end + 1]:
            right = "visible_return"
        else:
            right = _edge_reason(end + 1, phases, disc, kind, timing["diffs"], timing["gap_threshold"], phase_split) or "boundary"
        dur = float(np.sum(w[start : end + 1][np.isfinite(w[start : end + 1]) & (w[start : end + 1] > 0)]))
        seq = []
        for p in phases[start : end + 1]:
            name = names.get(int(p), f"unknown_{int(p)}")
            if not seq or seq[-1] != name:
                seq.append(name)
        left_c = left in ("episode_start", "discontinuity", "timestamp_gap", "phase_boundary", "continued_invisible")
        right_c = right in ("episode_end", "discontinuity", "timestamp_gap", "phase_boundary")
        rows.append(
            {
                "episode": ep,
                "task": task,
                "scope": "phase_segment" if phase_split else "task_run",
                "phase_id": int(phases[start]) if phase_split else "",
                "phase": names.get(int(phases[start]), f"unknown_{int(phases[start])}") if phase_split else "",
                "phase_sequence_json": _json(seq),
                "phase_boundary_count": max(0, len(seq) - 1),
                "start_frame": start,
                "end_frame": end,
                "n_frames": end - start + 1,
                "start_timestamp_s": float(ts[start]) if np.isfinite(ts[start]) else None,
                "end_timestamp_s": float(ts[end]) if np.isfinite(ts[end]) else None,
                "duration_s": dur,
                "left_boundary": left,
                "right_boundary": right,
                "left_censored": left_c,
                "right_censored": right_c,
                "lower_bound": left_c or right_c,
            }
        )
    return rows


def _phase_runs(ep, task, phases, names, ts, w, disc, kind, timing):
    rows = []
    start = 0
    n = len(phases)
    for i in range(1, n + 1):
        reason = "episode_end" if i == n else _edge_reason(i, phases, disc, kind, timing["diffs"], timing["gap_threshold"], True)
        if i == n or reason:
            end = i - 1
            left = (
                "episode_start" if start == 0 else _edge_reason(start, phases, disc, kind, timing["diffs"], timing["gap_threshold"], True)
            )
            duration = float(np.sum(w[start : end + 1][np.isfinite(w[start : end + 1]) & (w[start : end + 1] > 0)]))
            rows.append(
                {
                    "episode": ep,
                    "task": task,
                    "phase_id": int(phases[start]),
                    "phase": names.get(int(phases[start]), f"unknown_{int(phases[start])}"),
                    "start_frame": start,
                    "end_frame": end,
                    "n_frames": end - start + 1,
                    "start_timestamp_s": float(ts[start]) if np.isfinite(ts[start]) else None,
                    "end_timestamp_s": float(ts[end]) if np.isfinite(ts[end]) else None,
                    "duration_s": duration,
                    "left_boundary": left,
                    "right_boundary": reason,
                    "left_censored": left in ("episode_start", "discontinuity", "timestamp_gap"),
                    "right_censored": reason in ("episode_end", "discontinuity", "timestamp_gap"),
                }
            )
            start = i
    return rows


def _sample_indices(phases, names, quota):
    n = len(phases)
    quota = min(n, max(0, int(quota)))
    if not quota:
        return np.asarray([], dtype=int)
    labels = sorted(set(int(v) for v in phases), key=lambda v: (names.get(v, f"unknown_{v}"), v))
    groups = {v: np.flatnonzero(phases == v) for v in labels}
    allocation = {v: min(len(groups[v]), quota // len(labels)) for v in labels}
    remaining = quota - sum(allocation.values())
    while remaining:
        changed = False
        for v in labels:
            if allocation[v] < len(groups[v]):
                allocation[v] += 1
                remaining -= 1
                changed = True
                if not remaining:
                    break
        if not changed:
            break
    selected = []
    for v in labels:
        count = allocation[v]
        if count:
            a = groups[v]
            selected.append(a[np.rint(np.linspace(0, len(a) - 1, count)).astype(int)])
    return np.sort(np.concatenate(selected)) if selected else np.asarray([], dtype=int)


def _quota(rank, count):
    if count <= 0:
        return 0
    if count > PCA_TASK_CAP:
        return int(rank in set(np.rint(np.linspace(0, count - 1, PCA_TASK_CAP)).astype(int).tolist()))
    base, extra = divmod(PCA_TASK_CAP, count)
    return min(PCA_EPISODE_CAP, base + int(rank < extra))


def _pca(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return np.zeros((len(x), 2)), {
            "n_samples": len(x),
            "n_features": x.shape[1],
            "eigenvalues": [],
            "explained_variance_ratio": [],
            "method": "NumPy covariance eigendecomposition",
        }
    centered = x - x.mean(axis=0)
    cov = centered.T @ centered / (len(x) - 1)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0)
    xy = centered @ vectors[:, order[:2]]
    total = float(values.sum())
    return xy, {
        "n_samples": len(x),
        "n_features": x.shape[1],
        "eigenvalues": [float(v) for v in values[:2]],
        "explained_variance_ratio": (values[:2] / total).tolist() if total else [0.0, 0.0],
        "method": "NumPy centered covariance eigendecomposition; unscaled features",
    }


def _duration_row(kind, task, phase, rows):
    vals = [r["duration_s"] for r in rows if r.get("duration_s") is not None]
    s = stats(vals)
    return {
        "duration_kind": kind,
        "task": task,
        "phase": phase,
        "n_segments": len(vals),
        "left_censored_segments": sum(bool(r.get("left_censored")) for r in rows),
        "right_censored_segments": sum(bool(r.get("right_censored")) for r in rows),
        "lower_bound_segments": sum(bool(r.get("lower_bound", r.get("left_censored") or r.get("right_censored"))) for r in rows),
        **{f"duration_{k}": v for k, v in s.items()},
    }


def _apportion(total, capacity):
    den = sum(capacity)
    if not den or total <= 0:
        return [0] * len(capacity)
    exact = [total * c / den for c in capacity]
    base = [math.floor(v) for v in exact]
    order = sorted(range(len(base)), key=lambda i: (exact[i] - base[i], -i), reverse=True)
    for i in order[: total - sum(base)]:
        base[i] += 1
    return base


def _make_split(episodes):
    result = {"train": [], "val": [], "test": []}
    detail = {}
    names = ("train", "val", "test")
    for ti, task in enumerate(TASKS):
        eligible = sorted([r for r in episodes if r["task"] == task and r.get("split_eligible") is True], key=lambda r: r["episode"])
        n = len(eligible)
        exact = [n * v for v in SPLIT_RATIOS]
        targets = [math.floor(v) for v in exact]
        order = sorted(range(3), key=lambda i: (exact[i] - targets[i], -i), reverse=True)
        for i in order[: n - sum(targets)]:
            targets[i] += 1
        buckets = {"success": [], "failure": [], "unknown": []}
        for r in eligible:
            buckets["success" if r["success"] == 1 else "failure" if r["success"] == 0 else "unknown"].append(r)
        for label, offset in (("success", 1), ("failure", 2), ("unknown", 3)):
            rng = np.random.default_rng(SPLIT_SEED + ti * 101 + offset)
            if buckets[label]:
                buckets[label] = [buckets[label][i] for i in rng.permutation(len(buckets[label]))]
        counts = {label: [0, 0, 0] for label in buckets}
        capacity = targets.copy()
        labels = sorted((label for label in buckets if buckets[label]), key=lambda label: (len(buckets[label]), label))
        for li, label in enumerate(labels):
            allocation = capacity.copy() if li == len(labels) - 1 else _apportion(len(buckets[label]), capacity)
            # Preserve minority examples in each split when enough episodes and slots exist.
            active = [i for i in range(3) if capacity[i] > 0]
            if li < len(labels) - 1 and len(buckets[label]) >= len(active) and all(capacity[i] >= 2 for i in active):
                for i in active:
                    if allocation[i] == 0:
                        donors = [j for j in active if allocation[j] > 1]
                        if donors:
                            donor = max(donors, key=lambda j: allocation[j])
                            allocation[donor] -= 1
                            allocation[i] += 1
            counts[label] = allocation
            capacity = [capacity[i] - allocation[i] for i in range(3)]
        for label in counts:
            cursor = 0
            for i, name in enumerate(names):
                take = counts[label][i]
                result[name].extend(r["episode"] for r in buckets[label][cursor : cursor + take])
                cursor += take
            if cursor != len(buckets[label]):
                raise RuntimeError(f"unassigned {label} episodes for {task}")
        detail[task] = {
            "eligible_episodes": n,
            "target_counts": dict(zip(names, targets)),
            "class_counts": {label: dict(zip(names, vals)) for label, vals in counts.items()},
            "quality_excluded": sum(r["task"] == task and r["status"] == "valid" and not r.get("split_eligible") for r in episodes),
        }
    sets = {k: set(v) for k, v in result.items()}
    if sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]:
        raise RuntimeError("split leakage")
    return {
        "seed": SPLIT_SEED,
        "fractions": dict(zip(names, SPLIT_RATIOS)),
        "eligible_rule": "structural valid and quality_ok=true",
        "task_details": detail,
        "counts": {k: len(v) for k, v in result.items()},
        "no_episode_or_frame_leakage": True,
        "paths": result,
    }


def _episode_distributions(episodes):
    """Episode-weighted trajectory lengths and actual initial scene distribution."""
    rows = []
    for task in TASKS:
        selected = [r for r in episodes if r["task"] == task and r["status"] == "valid"]
        row = {"task": task, "episode_count": len(selected)}
        for key in (
            "num_steps",
            "duration_s",
            "configured_initial_distance_m",
            "actual_initial_distance_xy_m",
            "initial_object_goal_distance_xy_m",
            "initial_object_goal_distance_3d_m",
            "initial_object_z_m",
        ):
            values = [_float(r, key) for r in selected]
            row.update(_prefixed(key, [v if v is not None else np.nan for v in values]))
        for key in ("initial_robot_position", "initial_box_position", "initial_goal_position"):
            positions = []
            for episode in selected:
                value = episode.get(key)
                if isinstance(value, str):
                    value = json.loads(value) if value else None
                if value is not None:
                    positions.append(value)
            if positions:
                for axis, name in enumerate(("x", "y", "z")):
                    row.update(_prefixed(f"{key}_{name}_m", np.asarray(positions)[:, axis]))
        known = [_int(r, "success", -1) for r in selected]
        denominator = sum(value in (0, 1) for value in known)
        row["success_rate_known_labels"] = sum(value == 1 for value in known) / denominator if denominator else None
        row["hdf5_file_bytes"] = sum(_int(r, "hdf5_file_bytes") for r in selected)
        row["filesystem_allocated_bytes"] = sum(_int(r, "filesystem_allocated_bytes") for r in selected)
        rows.append(row)
    return rows


def _context_tables(samples, tasks, phases):
    if not tasks:
        return []
    t = np.asarray(tasks, dtype=object)
    p = np.asarray(phases, dtype=object)
    mats = {k: np.concatenate(v) for k, v in samples.items() if v}
    rows = []
    for task in TASKS:
        scopes = [("all", t == task)] + [(phase, (t == task) & (p == phase)) for phase in sorted(set(p[t == task].tolist()))]
        for source, matrix in mats.items():
            for phase, mask in scopes:
                for j, name in enumerate(CONTEXT_NAMES):
                    s = stats(matrix[mask, j])
                    rows.append(
                        {
                            "task": task,
                            "phase": phase,
                            "context_source": source,
                            "feature_index": j,
                            "feature": name,
                            "frame_count": s["count"],
                            "nonfinite_count": s["nonfinite_count"],
                            "sampling": "all structurally valid episode frames; per-episode mappings decoded before aggregation",
                            **{f"value_{k}": v for k, v in s.items() if k not in ("count", "nonfinite_count")},
                        }
                    )
    return rows


def _context_diff_table(diff):
    rows = []
    for (task, phase, pair), values in sorted(diff.items()):
        a = np.vstack(values)
        for j, name in enumerate(CONTEXT_NAMES):
            s = stats(a[:, j])
            rows.append(
                {
                    "task": task,
                    "phase": phase,
                    "comparison": pair,
                    "feature_index": j,
                    "feature": name,
                    "episode_count": s["count"],
                    "episode_mean_abs_difference_mean": s["mean"],
                    "episode_mean_abs_difference_median": s["median"],
                    "episode_mean_abs_difference_p90": s["p90"],
                    "episode_mean_abs_difference_p95": s["p95"],
                    "episode_mean_abs_difference_max": s["max"],
                }
            )
    return rows


def _plot_setup():
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 240,
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "grid.linewidth": 0.5,
        }
    )


def _plot_context_differences(out, differences):
    pairs = [v[0] for v in CTX_PAIRS]
    row_keys = []
    for task in TASKS:
        ps = sorted({phase for t, phase, _ in differences if t == task and phase != "all"})
        row_keys.append((task, "all"))
        row_keys.extend((task, p) for p in ps)
    matrices = []
    for pair in pairs:
        m = np.full((len(row_keys), len(CONTEXT_NAMES)), np.nan)
        for ri, (task, phase) in enumerate(row_keys):
            vals = differences.get((task, phase, pair), [])
            if vals:
                a = np.vstack(vals)
                for j in range(a.shape[1]):
                    col = a[:, j]
                    col = col[np.isfinite(col)]
                    if col.size:
                        m[ri, j] = col.mean()
        matrices.append(m)
    finite = (
        np.concatenate([m[np.isfinite(m)] for m in matrices if np.any(np.isfinite(m))])
        if any(np.any(np.isfinite(m)) for m in matrices)
        else np.asarray([])
    )
    vmax = max(float(np.quantile(finite, 0.98)), 1e-9) if finite.size else 1.0
    fig, axes = plt.subplots(3, 1, figsize=(15.5, max(10.5, 0.50 * len(row_keys) + 2)), sharex=True)
    image = None
    for ax, pair, m in zip(axes, pairs, matrices):
        image = ax.imshow(m, aspect="auto", interpolation="nearest", vmin=0, vmax=vmax, cmap="magma")
        ax.set_yticks(np.arange(len(row_keys)), [f"{t} / {p}" for t, p in row_keys])
        ax.set_title(pair.replace("_", " "))
        ax.set_ylabel("task / phase")
    short_names = []
    for prefix in ("position", "rotX", "rotZ", "lin_vel", "ang_vel", "target_delta"):
        short_names.extend(f"{prefix}.{axis}" for axis in ("x", "y", "z"))
    short_names.extend(("contact.L", "contact.R"))
    for prefix in ("handL", "handR", "handL_obj", "handR_obj"):
        short_names.extend(f"{prefix}.{axis}" for axis in ("x", "y", "z"))
    short_names.extend(("present", "task_indicator"))
    axes[-1].set_xticks(np.arange(len(CONTEXT_NAMES)), [f"{i}: {name}" for i, name in enumerate(short_names)], rotation=90)
    axes[-1].set_xlabel("Object Context channel; full definitions and units in context_features.csv")
    fig.subplots_adjust(left=0.23, right=0.87, bottom=0.18, top=0.94, hspace=0.28)
    if image is not None:
        color_axis = fig.add_axes((0.90, 0.24, 0.014, 0.64))
        fig.colorbar(image, cax=color_axis).set_label("Mean absolute difference, episode weighted (color cap P98)")
    fig.suptitle("Raw and policy Object Context differences (channel units differ)", y=0.985)
    fig.savefig(out / "context_difference_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


def _plots(out, episodes, task_stats, phase_stats, blackouts, tracks, differences, pca_data):
    _plot_setup()
    # Episode-balanced task visibility and pooled frame estimate.
    tasks = [t for t in TASKS if any(r["task"] == t and r["status"] == "valid" for r in episodes)]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    means = []
    stds = []
    pooled = []
    for task in tasks:
        rows = [r for r in episodes if r["task"] == task and r["status"] == "valid"]
        v = np.asarray([r["visible_rate"] for r in rows if r.get("visible_rate") is not None])
        means.append(float(v.mean()) if v.size else np.nan)
        stds.append(float(v.std()) if v.size else 0)
        n = sum(int(r.get("num_steps") or 0) for r in rows)
        pooled.append(sum(int(r.get("visible_frames") or 0) for r in rows) / n if n else np.nan)
    x = np.arange(len(tasks))
    ax.bar(
        x,
        means,
        yerr=stds,
        capsize=3,
        color=[COLORS[t] for t in tasks],
        alpha=0.82,
        edgecolor="black",
        linewidth=0.5,
        label="episode mean ± SD",
    )
    ax.scatter(x, pooled, marker="D", color="#222", s=22, label="frame pooled", zorder=3)
    ax.set_xticks(x, tasks)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Segmentation-visible fraction")
    ax.set_title("Box visibility by task")
    for i, v in enumerate(means):
        ax.text(
            i, min(1.02, v + 0.04), f"n={sum(r['task'] == tasks[i] and r['status'] == 'valid' for r in episodes)}", ha="center", fontsize=7
        )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "task_visible_rate.png", bbox_inches="tight")
    plt.close(fig)

    # Task-level blackout runs cross phase changes; open circles are censored lower bounds.
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    groups = [[r["duration_s"] for r in blackouts if r["task"] == t and r.get("duration_s") is not None] for t in TASKS]
    pos = np.arange(1, 4)
    if any(groups):
        bp = ax.boxplot(
            groups, positions=pos, widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": "#222", "linewidth": 1.2}
        )
        for patch, task in zip(bp["boxes"], TASKS):
            patch.set_facecolor(COLORS[task])
            patch.set_alpha(0.4)
        rng = np.random.default_rng(SPLIT_SEED)
        for x0, task, vals in zip(pos, TASKS, groups):
            rows = [r for r in blackouts if r["task"] == task and r.get("duration_s") is not None]
            for jitter, r in zip(rng.uniform(-0.12, 0.12, len(vals)), rows):
                ax.scatter(
                    x0 + jitter,
                    r["duration_s"],
                    s=12,
                    facecolors="none" if r["lower_bound"] else COLORS[task],
                    edgecolors=COLORS[task],
                    linewidths=0.6,
                )
        ax.scatter([], [], s=18, facecolors="none", edgecolors="#444", label="censored lower bound")
        ax.scatter([], [], s=18, color="#444", label="fully observed")
        ax.legend(frameon=False, loc="upper right")
    ax.set_xticks(pos, TASKS)
    ax.set_ylabel("Observed blackout duration (s)")
    ax.set_title("Task-level blackout runs\nsplit at episode/discontinuity; phase crossings retained")
    ax.text(
        0.01, -0.19, "Open markers are censored lower bounds; phase segments are reported separately.", transform=ax.transAxes, fontsize=7
    )
    fig.tight_layout()
    fig.savefig(out / "occlusion_duration.png", bbox_inches="tight")
    plt.close(fig)

    # Phase duration share.
    phase_names = sorted({r["phase"] for r in phase_stats if r.get("phase")})
    fig, ax = plt.subplots(figsize=(7.4, 4))
    x = np.arange(3)
    bottom = np.zeros(3)
    cmap = plt.get_cmap("tab20")
    totals = [sum(float(r.get("duration_s") or 0) for r in phase_stats if r["task"] == t) for t in TASKS]
    for j, phase in enumerate(phase_names):
        vals = []
        for task in TASKS:
            row = next((r for r in phase_stats if r["task"] == task and r["phase"] == phase), None)
            vals.append(float(row["duration_s"]) if row else 0)
        share = np.divide(vals, totals, out=np.zeros(3), where=np.asarray(totals) > 0)
        ax.bar(x, share, bottom=bottom, color=cmap(j % 20), label=phase, edgecolor="white", linewidth=0.3)
        bottom += share
    ax.set_xticks(x, TASKS)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Share of timestamp-weighted duration")
    ax.set_title("Decoded phase distribution by task")
    if phase_names:
        ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "phase_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # XY tracks and carry height.
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4), sharex=True, sharey=True)
    for ax, task in zip(axes, TASKS):
        selected = [r for r in tracks if r["task"] == task]
        cmap = plt.get_cmap("turbo")
        for i, r in enumerate(selected):
            color = cmap(i / max(1, len(selected) - 1))
            robot, obj, goal = r["robot"], r["object"], r["goal"]
            ax.plot(robot[:, 0], robot[:, 1], ":", lw=0.65, alpha=0.38, color=color)
            ax.plot(obj[:, 0], obj[:, 1], "-", lw=0.85, alpha=0.58, color=color)
            if len(robot):
                ax.scatter(robot[0, 0], robot[0, 1], marker="o", s=10, color=color)
                ax.scatter(obj[0, 0], obj[0, 1], marker="s", s=10, color=color)
                ax.scatter(goal[0, 0], goal[0, 1], marker="x", s=13, color="#111", alpha=0.55)
        ax.set_title(task)
        ax.set_xlabel("World x (m)")
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("World y (m)")
    axes[0].plot([], [], "k:", label="robot")
    axes[0].plot([], [], "k-", label="box")
    axes[0].scatter([], [], marker="x", color="black", label="initial goal")
    axes[0].legend(frameon=False)
    fig.suptitle("Robot and box trajectories (≤600 evenly spaced frames per episode)", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "robot_box_xy.png", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    carry = [r for r in tracks if r["task"] == "carry_box"]
    cmap = plt.get_cmap("turbo")
    for i, r in enumerate(carry):
        color = cmap(i / max(1, len(carry) - 1))
        ax.plot(r["time"], r["object"][:, 2], lw=0.75, alpha=0.52, color=color)
        ax.plot(r["time"], r["goal"][:, 2], ls="--", lw=0.6, alpha=0.33, color=color)
    ax.set_xlabel("Episode time (s)")
    ax.set_ylabel("World height (m)")
    ax.set_title("Carry box body-origin height and recorded goal height")
    ax.plot([], [], color="#444", label="box z")
    ax.plot([], [], color="#444", ls="--", label="goal z")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "carry_height.png", bbox_inches="tight")
    plt.close(fig)

    _plot_context_differences(out, differences)

    for name, (xy, tags, phases, metadata) in pca_data.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        if len(xy):
            for task in TASKS:
                mask = tags == task
                if np.any(mask):
                    axes[0].scatter(xy[mask, 0], xy[mask, 1], s=9, alpha=0.48, color=COLORS[task], label=task, linewidths=0)
            axes[0].legend(frameon=False, markerscale=1.5)
            unique = sorted(set(phases.tolist()))
            cmap = plt.get_cmap("turbo", max(1, len(unique)))
            codes = {p: i for i, p in enumerate(unique)}
            axes[1].scatter(xy[:, 0], xy[:, 1], c=[codes[p] for p in phases], cmap=cmap, s=9, alpha=0.55, linewidths=0)
            if unique:
                bar = fig.colorbar(
                    plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(vmin=0, vmax=max(1, len(unique) - 1)), cmap=cmap),
                    ax=axes[1],
                    ticks=np.arange(len(unique)),
                    fraction=0.046,
                    pad=0.04,
                )
                bar.ax.set_yticklabels(unique)
                bar.set_label("Decoded episode-local phase")
        else:
            for ax in axes:
                ax.text(0.5, 0.5, "Fewer than two finite samples", ha="center", va="center", transform=ax.transAxes)
        ratio = metadata.get("explained_variance_ratio", [])
        text = ", ".join(f"{100 * v:.1f}%" for v in ratio[:2]) or "n/a"
        for ax, title in zip(axes, ("Colored by task", "Colored by decoded phase")):
            ax.set_title(title)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
        fig.suptitle(
            f"{name}: NumPy PCA2 ({metadata.get('n_samples', 0)} balanced frames; variance {text})\nExploratory frames are temporally correlated.",
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(out / f"pca_{name}.png", bbox_inches="tight")
        plt.close(fig)


def analyze_dataset(dataset_root: Path, output_dir: Path, episode_steps: int) -> dict[str, Any]:
    root, out = dataset_root.resolve(), output_dir.resolve()
    if (out / "summary.json").exists():
        raise FileExistsError(f"Analysis output already exists: {out}; choose a new --output-dir")
    out.mkdir(parents=True, exist_ok=True)
    paths = discover_episodes(root)
    scanned = [load_episode(p, episode_steps=episode_steps, load_arrays=False) for p in paths]
    per_task = Counter(r["task"] for r in scanned if r["status"] == "valid")
    rank_counter = Counter()
    ranks = {}
    for r in scanned:
        if r["status"] == "valid":
            ranks[str(r["path"])] = rank_counter[r["task"]]
            rank_counter[r["task"]] += 1

    episodes = []
    integrity = []
    anomalies = []
    array_diags = []
    phase_rows = []
    mode_rows = []
    phase_runs = []
    occ_phase = []
    blackouts = []
    metrics = {}
    episode_durations = defaultdict(list)
    phase_durations = defaultdict(list)
    run_durations = defaultdict(list)
    occ_durations = defaultdict(list)
    context_diffs = defaultdict(list)
    context_values = {name: [] for name in CTX}
    context_value_tasks = []
    context_value_phases = []
    sample_tasks = []
    sample_phases = []
    zparts = []
    pparts = []
    latent_tasks = []
    latent_phases = []
    tracks = []
    depth_counts = Counter()
    disc_counts = Counter()
    total_logical = total_allocated = total_file = total_fs_allocated = 0
    quality_ok_count = 0
    status_counts = Counter(r["status"] for r in scanned)

    for scan in scanned:
        p, task = Path(scan["path"]), str(scan["task"])
        ep = p.relative_to(root).as_posix()
        infos = scan["dataset_info"]
        logical = sum(i["logical_bytes"] for i in infos)
        allocated = sum(i["allocated_bytes"] for i in infos)
        try:
            file_bytes = p.stat().st_size
        except OSError:
            file_bytes = 0
        total_logical += logical
        total_allocated += allocated
        total_file += file_bytes
        total_fs_allocated += int(p.stat().st_blocks * 512)
        integrity.append(
            {
                "episode": ep,
                "task": task,
                "status": scan["status"],
                "contract_ok": scan["contract_ok"],
                "num_steps": scan.get("attrs", {}).get("num_steps"),
                "termination_reason": scan.get("attrs", {}).get("termination_reason"),
                "schema_version": scan.get("attrs", {}).get("schema_version"),
                "finalized": scan.get("attrs", {}).get("finalized"),
                "integrity_errors_json": _json(scan.get("integrity_errors", [])),
                "dataset_count": len(infos),
                "logical_dataset_bytes": logical,
                "allocated_dataset_bytes": allocated,
                "hdf5_file_bytes": file_bytes,
            }
        )
        for issue in scan.get("diagnostics", []):
            _anomaly(anomalies, ep, task, "error" if scan["status"] == "corrupt" else "warning", "integrity", "episode", details=issue)
        if scan["status"] != "valid":
            episodes.append(_base_row(scan, root))
            continue
        rec = load_episode(p, episode_steps=episode_steps, load_arrays=True)
        if rec["status"] != "valid":
            status_counts["valid"] -= 1
            status_counts[rec["status"]] += 1
            episodes.append(_base_row(rec, root))
            continue
        a, attrs = rec["arrays"], rec["attrs"]
        names, mnames = rec["phase_names"], rec["mode_names"]
        issues = list(rec["quality_issues"])
        for issue in issues:
            _anomaly(anomalies, ep, task, "error", "array_quality", "dataset_or_attribute", details=issue)
        array_diags.extend(_array_diags(rec, ep, task, anomalies))
        phases = np.asarray(a["phase"], dtype=np.int64).reshape(-1)
        modes = np.asarray(a["mode"], dtype=np.int64).reshape(-1)
        ts = np.asarray(a["timestamp"], dtype=np.float64).reshape(-1)
        disc = np.asarray(a["discontinuity"]).reshape(-1)
        kind = np.asarray(a["discontinuity_kind"]).reshape(-1)
        vis_raw = np.asarray(a["visible"]).reshape(-1)
        vis = vis_raw.astype(bool)
        pixels = np.asarray(a["visible_pixels"], dtype=np.float64).reshape(-1)
        occ = np.asarray(a["image_occupancy"], dtype=np.float64).reshape(-1)
        contact = np.asarray(a["physical_contact"], dtype=np.float64)
        robot = np.asarray(a["robot/position"], dtype=np.float64)
        obj = np.asarray(a["object/position"], dtype=np.float64)
        goal = np.asarray(a["goal_position"], dtype=np.float64)
        n = len(ts)
        w, timing = _time_weights(ts, _float(attrs, "control_dt"))
        for key in ("nonfinite", "nonpositive", "large_gap", "missing"):
            if timing[key]:
                issues.append(f"timestamp_{key}={timing[key]}")
                _anomaly(
                    anomalies, ep, task, "error", "timestamp_anomaly", key, timing[key], {k: v for k, v in timing.items() if k != "diffs"}
                )
        pixel_count = int(np.prod(a["depth_mm"].shape[1:]))
        checks = (
            ("visible_pixels_upper_bound", int(np.count_nonzero(pixels > pixel_count)), "visibility_consistency"),
            (
                "occupancy_pixel_ratio",
                int(np.count_nonzero(~np.isclose(occ, pixels / pixel_count, rtol=1e-6, atol=1e-9))),
                "visibility_consistency",
            ),
            ("visible", int(np.count_nonzero(~np.isin(vis_raw, [0, 1]))), "categorical_domain"),
            ("visible_pixels", int(np.count_nonzero(~np.isfinite(pixels) | (pixels < 0))), "numeric_domain"),
            ("image_occupancy", int(np.count_nonzero(~np.isfinite(occ) | (occ < 0) | (occ > 1))), "numeric_domain"),
            ("physical_contact", int(np.count_nonzero(~np.isin(contact, [0, 1]))), "categorical_domain"),
            ("discontinuity", int(np.count_nonzero(~np.isin(disc, [0, 1]))), "categorical_domain"),
            ("unknown_discontinuity_bits", int(np.count_nonzero((kind.astype(np.int64) & ~DISC_BITS) != 0)), "unknown_discontinuity_bits"),
            ("discontinuity_flag_mismatch", int(np.count_nonzero((kind != 0) != disc.astype(bool))), "discontinuity_consistency"),
            ("visible_pixels_mismatch", int(np.count_nonzero(vis != (pixels > 0))), "visibility_consistency"),
        )
        for field, count, code in checks:
            if count:
                issues.append(f"{field} anomaly count={count}")
                _anomaly(anomalies, ep, task, "error", code, field, count)
        unknown_phase = sorted(set(np.unique(phases).astype(int)) - set(names))
        unknown_mode = sorted(set(np.unique(modes).astype(int)) - set(mnames))
        for field, unknown in (("phase", unknown_phase), ("mode", unknown_mode)):
            if unknown:
                issues.append(f"{field} ids absent from local mapping: {unknown}")
                _anomaly(anomalies, ep, task, "error", "unknown_episode_label", field, len(unknown), unknown)

        depth = np.asarray(a["depth_mm"])
        zero = depth == DEPTH_ZERO
        saturated = depth == DEPTH_SATURATED
        unsaturated = (depth > 0) & (depth < DEPTH_SATURATED)
        depth_counts["total_pixels"] += depth.size
        depth_counts["zero_invalid_pixels"] += int(zero.sum())
        depth_counts["saturated_65535_pixels"] += int(saturated.sum())
        depth_counts["nonzero_encoded_pixels"] += int((depth != 0).sum())
        depth_counts["unsaturated_nonzero_pixels"] += int(unsaturated.sum())
        depth_info = {
            "depth_total_pixels": int(depth.size),
            "depth_zero_invalid_pixels": int(zero.sum()),
            "depth_saturated_65535_pixels": int(saturated.sum()),
            "depth_nonzero_encoded_pixels": int((depth != 0).sum()),
            "depth_unsaturated_nonzero_pixels": int(unsaturated.sum()),
            "depth_zero_invalid_rate": float(zero.mean()),
            "depth_saturated_rate": float(saturated.mean()),
        }
        depth_info.update(_prefixed("depth_unsaturated_mm", depth[unsaturated]))
        disc_counts["discontinuity_rows"] += int(np.count_nonzero(kind))
        for bit, name in ((1, "goal_change"), (2, "box_relocation"), (4, "forced_fall")):
            disc_counts[name] += int(np.count_nonzero(kind.astype(int) & bit))

        goal_dist = np.linalg.norm(obj[:, :2] - goal[:, :2], axis=1)
        goal_dist3 = np.linalg.norm(obj - goal, axis=1)
        initial_xy = (
            float(np.linalg.norm(obj[0, :2] - robot[0, :2]))
            if n and np.all(np.isfinite(obj[0, :2])) and np.all(np.isfinite(robot[0, :2]))
            else None
        )
        initial_recorded = _float(attrs, "initial_distance")
        initial_config = _float(attrs, "configured_initial_distance")
        if initial_xy is not None and initial_recorded is not None and abs(initial_xy - initial_recorded) > 1e-4:
            issues.append("initial_distance attribute differs from first positions")
            _anomaly(
                anomalies,
                ep,
                task,
                "warning",
                "initial_distance_mismatch",
                "initial_distance",
                details={"recorded": initial_recorded, "recomputed_xy": initial_xy},
            )
        if initial_config is None:
            _anomaly(anomalies, ep, task, "warning", "missing_randomization_metadata", "configured_initial_distance")

        idxall = np.arange(n)
        _append_group(metrics, ("task", task, ""), ep, idxall, vis, pixels, occ, w, contact, obj[:, 2], goal[:, 2], goal_dist)
        for value in sorted(np.unique(phases).tolist()):
            label = names.get(int(value), f"unknown_{int(value)}")
            idx = np.flatnonzero(phases == value)
            _append_group(metrics, ("phase", task, label), ep, idx, vis, pixels, occ, w, contact, obj[:, 2], goal[:, 2], goal_dist)
            os = stats(occ[idx])
            phase_rows.append(
                {
                    "episode": ep,
                    "task": task,
                    "phase_id": int(value),
                    "phase": label,
                    "frame_count": len(idx),
                    "duration_s": float(np.sum(w[idx][np.isfinite(w[idx]) & (w[idx] > 0)])),
                    "visible_frame_count": int(vis[idx].sum()),
                    "visible_rate_frames": _rate(vis[idx]),
                    "visible_rate_time": _weighted_rate(vis[idx], w[idx]),
                    "left_physical_contact_rate": _rate(contact[idx, 0]),
                    "right_physical_contact_rate": _rate(contact[idx, 1]),
                    "bilateral_physical_contact_rate": _rate(np.all(contact[idx] > 0, axis=1)),
                    "visible_pixels_mean": stats(pixels[idx])["mean"],
                    "occupancy_mean": os["mean"],
                    "occupancy_median": os["median"],
                    "occupancy_p90": os["p90"],
                    "occupancy_p95": os["p95"],
                    "occupancy_max": os["max"],
                    "object_height_m_mean": stats(obj[idx, 2])["mean"],
                    "goal_height_m_mean": stats(goal[idx, 2])["mean"],
                    "object_goal_distance_xy_m_mean": stats(goal_dist[idx])["mean"],
                }
            )
            phase_durations[(task, label)].append({"duration_s": phase_rows[-1]["duration_s"]})
        for value in sorted(np.unique(modes).tolist()):
            label = mnames.get(int(value), f"unknown_{int(value)}")
            idx = np.flatnonzero(modes == value)
            _append_group(metrics, ("mode", task, label), ep, idx, vis, pixels, occ, w, contact, obj[:, 2], goal[:, 2], goal_dist)
            mode_rows.append(
                {
                    "episode": ep,
                    "task": task,
                    "mode_id": int(value),
                    "mode": label,
                    "frame_count": len(idx),
                    "duration_s": float(np.sum(w[idx][np.isfinite(w[idx]) & (w[idx] > 0)])),
                    "visible_rate_frames": _rate(vis[idx]),
                    "left_physical_contact_rate": _rate(contact[idx, 0]),
                    "right_physical_contact_rate": _rate(contact[idx, 1]),
                }
            )

        runs = _phase_runs(ep, task, phases, names, ts, w, disc, kind, timing)
        phase_runs.extend(runs)
        for row in runs:
            run_durations[(task, row["phase"])].append(row)
        po = _occlusion_runs(ep, task, phases, names, ts, w, vis, disc, kind, timing, True)
        bo = _occlusion_runs(ep, task, phases, names, ts, w, vis, disc, kind, timing, False)
        occ_phase.extend(po)
        blackouts.extend(bo)
        for row in po:
            occ_durations[(task, row["phase"])].append(row)
        episode_durations[task].append({"duration_s": timing["duration_s"]})

        contexts = {name: np.asarray(a[name], dtype=np.float64) for name in CTX}
        for source in CTX:
            context_values[source].append(np.asarray(a[source], dtype=np.float32))
        context_value_tasks.extend([task] * n)
        context_value_phases.extend([names.get(int(v), f"unknown_{int(v)}") for v in phases])
        scopes = [("all", np.ones(n, dtype=bool))] + [(names.get(int(v), f"unknown_{int(v)}"), phases == v) for v in np.unique(phases)]
        for phase, mask in scopes:
            for comparison, left_name, right_name in CTX_PAIRS:
                left, right = contexts[left_name][mask], contexts[right_name][mask]
                valid = np.isfinite(left) & np.isfinite(right)
                d = np.abs(left - right)
                means = np.full(len(CONTEXT_NAMES), np.nan)
                for j in range(len(CONTEXT_NAMES)):
                    use = valid[:, j]
                    if np.any(use):
                        means[j] = float(d[use, j].mean())
                context_diffs[(task, phase, comparison)].append(means)

        rank = ranks.get(str(p), 0)
        quota = _quota(rank, per_task[task])
        chosen = _sample_indices(phases, names, quota)
        if chosen.size:
            zparts.append(np.asarray(a["actions/z"][chosen], dtype=np.float32))
            pparts.append(np.asarray(a["actions/actor_prompt"][chosen], dtype=np.float32))
            latent_tasks.extend([task] * len(chosen))
            latent_phases.extend([names.get(int(phases[i]), f"unknown_{int(phases[i])}") for i in chosen])
            sample_tasks.extend([task] * len(chosen))
            sample_phases.extend([names.get(int(phases[i]), f"unknown_{int(phases[i])}") for i in chosen])

        take = min(n, TRAJECTORY_CAP)
        ti = np.rint(np.linspace(0, n - 1, take)).astype(int) if take else np.asarray([], dtype=int)
        if ti.size:
            good = (
                np.all(np.isfinite(robot[ti]), axis=1)
                & np.all(np.isfinite(obj[ti]), axis=1)
                & np.all(np.isfinite(goal[ti]), axis=1)
                & np.isfinite(ts[ti])
            )
            ti = ti[good]
        if ti.size:
            origin = ts[0] if np.isfinite(ts[0]) else 0.0
            track = {
                "task": task,
                "episode": ep,
                "time": ts[ti] - origin,
                "robot": robot[ti].copy(),
                "object": obj[ti].copy(),
                "goal": goal[ti].copy(),
            }
            segment = np.cumsum((disc != 0) | (kind != 0))
            jumps = np.flatnonzero(np.diff(segment[ti]) != 0)
            for field in ("robot", "object", "goal"):
                track[field][jumps] = np.nan
            tracks.append(track)

        hidden = [r for r in bo if r.get("duration_s") is not None]
        longest = max((r["duration_s"] for r in hidden), default=0.0)
        metrics_row = {
            "duration_s": timing["duration_s"],
            "nominal_duration_s": n * timing["ref_dt"] if timing["ref_dt"] is not None else None,
            "timestamp_span_s": timing["timestamp_span_s"],
            "timestamp_reference_dt_s": timing["ref_dt"],
            "timestamp_reference_dt_source": timing["dt_source"],
            "timestamp_gap_threshold_s": timing["gap_threshold"],
            "timestamp_nonfinite_count": timing["nonfinite"],
            "timestamp_nonpositive_interval_count": timing["nonpositive"],
            "timestamp_large_gap_count": timing["large_gap"],
            "timestamp_missing_interval_count": timing["missing"],
            "timestamp_valid_interval_count": timing["valid_intervals"],
            "timestamp_positive_dt_median_s": timing["positive_dt_median"],
            "timestamp_positive_dt_p95_s": timing["positive_dt_p95"],
            "timestamp_positive_dt_max_s": timing["positive_dt_max"],
            "discontinuity_rows": int(np.count_nonzero(kind)),
            "discontinuity_goal_change_rows": int(np.count_nonzero(kind.astype(int) & 1)),
            "discontinuity_box_relocation_rows": int(np.count_nonzero(kind.astype(int) & 2)),
            "discontinuity_forced_fall_rows": int(np.count_nonzero(kind.astype(int) & 4)),
            "visible_frames": int(vis.sum()),
            "visible_rate": _rate(vis),
            "visible_rate_time": _weighted_rate(vis, w),
            "longest_blackout_s": longest,
            "longest_blackout_lower_bound": any(r["duration_s"] == longest and r["lower_bound"] for r in hidden),
            "occlusion_run_count": len(bo),
            "physical_contact_left_rate": _rate(contact[:, 0]),
            "physical_contact_right_rate": _rate(contact[:, 1]),
            "physical_contact_bilateral_rate": _rate(np.all(contact > 0, axis=1)),
            "physical_contact_source_observed": attrs.get("physical_contact_source"),
            "phase_count": len(np.unique(phases)),
            "mode_count": len(np.unique(modes)),
            "logical_dataset_bytes": logical,
            "allocated_dataset_bytes": allocated,
            "actual_initial_distance_xy_m": initial_xy,
            "initial_object_goal_distance_xy_m": float(goal_dist[0]) if n else None,
            "initial_object_goal_distance_3d_m": float(goal_dist3[0]) if n else None,
            "initial_object_z_m": float(obj[0, 2]) if n and np.isfinite(obj[0, 2]) else None,
            "initial_goal_position": goal[0].tolist() if n else None,
            **depth_info,
            **_prefixed("image_occupancy", occ),
            **_prefixed("visible_pixels", pixels),
            **_prefixed("object_height_m", obj[:, 2]),
            **_prefixed("goal_height_m", goal[:, 2]),
            **_prefixed("object_goal_distance_xy_m", goal_dist),
            **_prefixed("object_goal_distance_3d_m", goal_dist3),
        }
        quality = not issues
        quality_ok_count += int(quality)
        rec["quality_issues"] = issues
        rec["quality_ok"] = quality
        episodes.append({**_base_row(rec, root), **metrics_row})

    # Pooled frame statistics by task, episode-local phase, and decoded mode.
    task_stats = []
    phase_stats = []
    mode_stats = []
    for key, g in sorted(metrics.items()):
        row = _group_summary(key, g)
        (task_stats if key[0] == "task" else phase_stats if key[0] == "phase" else mode_stats).append(row)
    duration_stats = []
    for task in TASKS:
        duration_stats.extend(
            (
                _duration_row("episode_total", task, "", episode_durations[task]),
                _duration_row("blackout_task_run", task, "", [r for r in blackouts if r["task"] == task]),
            )
        )
    for (task, phase), rows in sorted(run_durations.items()):
        duration_stats.append(_duration_row("phase_dwell_run", task, phase, rows))
    for (task, phase), rows in sorted(phase_durations.items()):
        duration_stats.append(_duration_row("phase_total_per_episode", task, phase, rows))
    for (task, phase), rows in sorted(occ_durations.items()):
        duration_stats.append(_duration_row("blackout_phase_segment", task, phase, rows))
    context_features = _context_tables(context_values, context_value_tasks, context_value_phases)
    context_diff_rows = _context_diff_table(context_diffs)

    # Same balanced rows for both PCA projections; omit nonfinite latent rows from both.
    if zparts:
        z = np.concatenate(zparts)
        prompt = np.concatenate(pparts)
        keep = np.all(np.isfinite(z), axis=1) & np.all(np.isfinite(prompt), axis=1)
        skipped = int(len(keep) - keep.sum())
        if skipped:
            _anomaly(anomalies, "", "", "warning", "pca_nonfinite_rows_omitted", "latent", skipped, "Removed from both PCA projections.")
        z, prompt = z[keep], prompt[keep]
        tags = np.asarray(latent_tasks, dtype=str)[keep]
        phases = np.asarray(latent_phases, dtype=str)[keep]
    else:
        z = prompt = np.empty((0, 256))
        tags = phases = np.asarray([], dtype=str)
        skipped = 0
    zxy, zm = _pca(z)
    pxy, pm = _pca(prompt)
    pca_data = {"canonical_z": (zxy, tags, phases, zm), "actor_prompt": (pxy, tags, phases, pm)}
    clean_counts = {task: int(np.count_nonzero(tags == task)) for task in TASKS}

    split = _make_split(episodes)
    for name in ("train", "val", "test"):
        (out / f"{name}.txt").write_text("".join(f"{p}\n" for p in split["paths"][name]), encoding="utf-8")
    (out / "split.json").write_text(json.dumps(split, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")
    episode_distributions = _episode_distributions(episodes)
    outputs = (
        ("episodes.csv", episodes),
        ("episode_distributions.csv", episode_distributions),
        ("integrity.csv", integrity),
        ("array_diagnostics.csv", array_diags),
        ("anomalies.csv", anomalies),
        ("phases.csv", phase_rows),
        ("phase_runs.csv", phase_runs),
        ("phase_stats.csv", phase_stats),
        ("modes.csv", mode_rows),
        ("mode_stats.csv", mode_stats),
        ("occlusion_runs.csv", occ_phase),
        ("blackout_runs.csv", blackouts),
        ("duration_stats.csv", duration_stats),
        ("task_stats.csv", task_stats),
        ("context_features.csv", context_features),
        ("context_differences.csv", context_diff_rows),
    )
    for name, rows in outputs:
        _write_csv(out / name, rows)
    _plots(out, episodes, task_stats, phase_stats, blackouts, tracks, context_diffs, pca_data)

    sensor_path = REPO_ROOT / "humanoidverse/config/sensors/d435i.yaml"
    sensor = OmegaConf.to_container(OmegaConf.load(sensor_path), resolve=True)
    counts = Counter(r["status"] for r in episodes)
    task_counts = {}
    for task in TASKS:
        subset = [r for r in episodes if r["task"] == task]
        task_counts[task] = {
            "files": len(subset),
            "valid": sum(r["status"] == "valid" for r in subset),
            "incomplete": sum(r["status"] == "incomplete" for r in subset),
            "corrupt": sum(r["status"] == "corrupt" for r in subset),
            "quality_ok": sum(r["status"] == "valid" and r.get("quality_ok") is True for r in subset),
            "split_eligible": sum(r.get("split_eligible") is True for r in subset),
            "success": sum(r["status"] == "valid" and r.get("success") == 1 for r in subset),
            "failure": sum(r["status"] == "valid" and r.get("success") == 0 for r in subset),
            "success_unknown": sum(r["status"] == "valid" and r.get("success") == -1 for r in subset),
        }
    summary = {
        "script": "analyze_object_state.py",
        "dataset_root": str(root),
        "output_dir": str(out),
        "episode_steps_contract_limit": episode_steps,
        "schema_version": 3,
        "normal_termination_reasons": sorted(NORMAL_TERMINATION_REASONS),
        "episode_file_count": len(episodes),
        "valid_count": counts["valid"],
        "incomplete_count": counts["incomplete"],
        "corrupt_count": counts["corrupt"],
        "quality_ok_valid_count": quality_ok_count,
        "quality_failed_valid_count": max(0, counts["valid"] - quality_ok_count),
        "task_counts": task_counts,
        "episode_distributions": episode_distributions,
        "termination_reason_counts": dict(
            Counter(str(r.get("termination_reason") or "missing") for r in episodes if r["status"] == "valid")
        ),
        "success_definition": "Stored success attribute; 0 is a finalized failure, -1 unknown. ever_completed is separate.",
        "duration_method": "Finite positive timestamp differences up to 3x reference dt plus one estimated final control_dt. N regular pre-control samples count as N*dt; bad intervals are excluded and reported.",
        "discontinuity_method": "Episode-local kind bitmask is set on first pre-control row after event; keep row and split incoming run edge. Task blackout runs cross phase changes; phase segments are separate.",
        "occlusion_interpretation": "A run censored at episode/discontinuity/timestamp/phase boundary is an observed lower bound, not full latent blackout duration.",
        "depth_encoding": {
            "zero_mm": "invalid/nonpositive/nonfinite",
            "65535_mm": "saturated uint16, distinct from invalid zero",
            "quantiles": "unsaturated nonzero depth pixels",
            "sensor_config_path": str(sensor_path),
            "sensor_config": sensor,
        },
        "physical_contact_source": "Recorded binary MuJoCo hand-body/box-geom contact pairs per episode physical_contact_source/order attrs; not force values.",
        "context": {
            "raw": "object_context = raw state[64:98]",
            "policy_state": "actual policy state[64:98]",
            "policy_privileged": "actual policy privileged_state[463:497]",
            "channel_names": list(CONTEXT_NAMES),
            "channel_33_note": "ActorObservation.build omits task_id; build_object_context defaults channel 33 to object_present, duplicating channel 32.",
            "distribution_sampling": "Context feature statistics use all structurally valid frames; differences use full episode data reduced to episode/channel means.",
        },
        "randomization_metadata": "configured_initial_distance_m, recorded_initial_distance_xy_m and recomputed actual_initial_distance_xy_m remain separate; exact initial_conditions_json and scene_parameters_json are in episodes.csv/attrs_json.",
        "depth_counts": dict(depth_counts),
        "discontinuity_counts": dict(disc_counts),
        "disk_usage": {
            "logical_dataset_bytes": total_logical,
            "allocated_dataset_bytes": total_allocated,
            "hdf5_file_bytes": total_file,
            "filesystem_allocated_bytes": total_fs_allocated,
            "scope": "episode HDF5 files; scene-generator artifacts excluded",
            "allocated_dataset_bytes_excludes_hdf5_metadata": True,
        },
        "pca": {
            "method": "NumPy centered covariance eigendecomposition, 2 components, unscaled features",
            "sampling_cap_per_task": PCA_TASK_CAP,
            "sampling_cap_per_episode": PCA_EPISODE_CAP,
            "samples_by_task_after_finite_filter": clean_counts,
            "nonfinite_rows_skipped_from_both_projections": skipped,
            "sampling": "Sorted file order, episode/task/phase balanced, evenly spaced within decoded phase.",
            "temporal_correlation_note": "Exploratory PCA frame samples are temporally correlated.",
            "scope": "All structurally valid episodes across descriptive dataset splits; paired nonfinite latent rows excluded. Quality failures remain in descriptive statistics but are excluded from training split lists. These PCA fits are not training preprocessing.",
            "canonical_z": zm,
            "actor_prompt": pm,
        },
        "split": {k: v for k, v in split.items() if k != "paths"},
        "strict_anomaly_count": len(anomalies),
        "anomaly_severity_counts": dict(Counter(r["severity"] for r in anomalies)),
        "outputs": [name for name, _ in outputs]
        + [
            "summary.json",
            "split.json",
            "train.txt",
            "val.txt",
            "test.txt",
            "task_visible_rate.png",
            "occlusion_duration.png",
            "phase_distribution.png",
            "robot_box_xy.png",
            "carry_height.png",
            "context_difference_heatmaps.png",
            "pca_canonical_z.png",
            "pca_actor_prompt.png",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only analysis of finalized schema-3 object-state episodes.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--episode-steps", type=int, default=3000)
    args = parser.parse_args()
    if args.episode_steps <= 0:
        parser.error("--episode-steps must be positive")
    root = args.dataset_root if args.dataset_root.is_absolute() else REPO_ROOT / args.dataset_root
    out = args.output_dir if args.output_dir.is_absolute() else REPO_ROOT / args.output_dir
    result = analyze_dataset(root, out, args.episode_steps)
    print(
        f"[object-state-analysis] files={result['episode_file_count']} valid={result['valid_count']} incomplete={result['incomplete_count']} corrupt={result['corrupt_count']} output={result['output_dir']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
