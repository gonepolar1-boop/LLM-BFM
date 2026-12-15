"""Audit, split, and invert PL-BC v0 teacher episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

_IBFM_ROOT = Path(__file__).resolve().parents[1]
if str(_IBFM_ROOT) not in sys.path:
    sys.path.insert(0, str(_IBFM_ROOT))

import h5py
import numpy as np
import torch

from humanoidverse.agents.buffers.plbc import (
    DEPTH_SIZE,
    TASKS,
    _sequence_ranges,
    load_manifest,
    resolve_scene_path,
)

SOURCE_FIELDS = {
    "depth_mm": DEPTH_SIZE,
    "state": (64,),
    "last_action": (29,),
    "history_actor": (372,),
    "actions/q_target": (29,),
}
SPLIT_NAMES = ("train", "val", "test")
INVERSION_CONFIG = {
    "name": "adam_dls_fit_latents_v1",
    "max_steps": 96,
    "dls_steps": 6,
    "tolerance": 1e-5,
    "lr": 0.05,
    "initialization": "projected_seeded_gaussian_then_previous_finite_best_z",
}
CONTROL_MAPPING_KEYS = (
    "joint_names",
    "defaults",
    "target_scale",
    "limits",
    "kp",
    "kd",
    "effort",
    "normalize_action_to",
    "action_clip",
)


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.ndarray):
        return [_decode(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _decode(value.item())
    return value


def _json_hash(value: Any) -> str:
    encoded = json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _control_mapping_hash(spec: dict[str, Any]) -> str:
    canonical = {key: spec[key] for key in CONTROL_MAPPING_KEYS}
    for key in ("defaults", "target_scale", "kp", "kd", "effort", "limits"):
        canonical[key] = np.asarray(canonical[key], dtype=np.float32).astype(np.float64).tolist()
    canonical["normalize_action_to"] = float(spec["normalize_action_to"])
    canonical["action_clip"] = float(spec["action_clip"])
    canonical["joint_names"] = [str(name) for name in spec["joint_names"]]
    return _json_hash(canonical)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _dataset(handle: h5py.File, key: str) -> h5py.Dataset | None:
    return handle[key] if key in handle else None


def _task_for(handle: h5py.File) -> str | None:
    value = _decode(handle.attrs.get("task", ""))
    return str(value) if value in TASKS else None


def _parse_scene_parameters(raw: Any) -> dict[str, Any]:
    value = _decode(raw)
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("scene_parameters_json must decode to a mapping")
    return value


def _finite_rows(values: np.ndarray) -> np.ndarray:
    return np.isfinite(values).reshape(values.shape[0], -1).all(axis=1)


def _ranges_with_gaps(valid: np.ndarray) -> list[list[int]]:
    return [[int(start), int(stop)] for start, stop in _sequence_ranges(valid)]


def _audit_episode(path: Path, dataset_root: Path) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": path.relative_to(dataset_root).as_posix(),
        "usable": False,
        "errors": [],
        "warnings": [],
    }
    record["sha256"] = _sha256_file(path)
    record["source_sha256"] = record["sha256"]
    record["episode_id"] = path.stem
    try:
        with h5py.File(path, "r") as handle:
            task = _task_for(handle)
            record["task"] = task
            if "episode_id" not in handle.attrs:
                record["errors"].append("missing attribute episode_id")
            else:
                record["episode_id"] = str(_decode(handle.attrs["episode_id"]))
            record["schema_version"] = int(handle.attrs.get("schema_version", -1))
            record["finalized"] = bool(handle.attrs.get("finalized", 0))
            record["termination_reason"] = str(_decode(handle.attrs.get("termination_reason", "unknown")))
            record["success"] = int(handle.attrs.get("success", -1))
            record["seed"] = int(handle.attrs.get("seed", -1))
            record["seed_known"] = bool(handle.attrs.get("seed_known", 0))
            record["scene_parameters"] = _parse_scene_parameters(handle.attrs.get("scene_parameters_json", "{}"))
            if not isinstance(record["scene_parameters"].get("box_config"), dict):
                record["errors"].append("scene_parameters_json is missing the parsed box_config mapping")
            for field in ("initial_robot_position", "initial_robot_rotation", "initial_box_position", "initial_box_rotation", "goal_position"):
                if field in handle.attrs:
                    record[field] = _json_value(_decode(handle.attrs[field]))
                    widths = {
                        "initial_robot_position": 3,
                        "initial_robot_rotation": 4,
                        "initial_box_position": 3,
                        "initial_box_rotation": 4,
                        "goal_position": 3,
                    }
                    vector = np.asarray(_decode(handle.attrs[field]), dtype=np.float64).reshape(-1)
                    if vector.shape != (widths[field],) or not np.isfinite(vector).all():
                        record["errors"].append(f"attribute {field} must be finite with {widths[field]} values")
                else:
                    record["errors"].append(f"missing attribute {field}")
            for field in ("box_size", "box_mass"):
                if field in handle.attrs:
                    record[field] = _json_value(_decode(handle.attrs[field]))
                    value = np.asarray(_decode(handle.attrs[field]), dtype=np.float64)
                    if not np.isfinite(value).all():
                        record["errors"].append(f"attribute {field} contains non-finite values")
                    if field == "box_size" and value.size != 3:
                        record["errors"].append("attribute box_size must contain 3 values")
                    if field == "box_mass" and value.size != 1:
                        record["errors"].append("attribute box_mass must be scalar")
                else:
                    record["errors"].append(f"missing attribute {field}")
            record["num_steps_attr"] = int(handle.attrs.get("num_steps", -1))
            record["dataset_shapes"] = {}
            record["nonfinite_frames"] = {}
            required_lengths: list[int] = []
            for key, trailing_shape in SOURCE_FIELDS.items():
                dataset = _dataset(handle, key)
                if dataset is None:
                    record["errors"].append(f"missing dataset {key}")
                    continue
                record["dataset_shapes"][key] = {"shape": list(dataset.shape), "dtype": str(dataset.dtype)}
                if dataset.ndim != len(trailing_shape) + 1 or tuple(dataset.shape[1:]) != trailing_shape:
                    record["errors"].append(f"{key} has shape {dataset.shape}; expected [T,{','.join(map(str, trailing_shape))}]")
                    continue
                expected_dtype = np.dtype("uint16") if key == "depth_mm" else np.dtype("float32")
                if dataset.dtype != expected_dtype:
                    record["errors"].append(f"{key} has dtype {dataset.dtype}; expected {expected_dtype}")
                required_lengths.append(int(dataset.shape[0]))
            if not required_lengths:
                record["errors"].append("no required frame datasets")
                return record
            length = required_lengths[0]
            record["length"] = length
            if any(item != length for item in required_lengths):
                record["errors"].append(f"required dataset lengths disagree: {required_lengths}")
            if record["num_steps_attr"] != length:
                record["errors"].append(f"num_steps={record['num_steps_attr']} differs from dataset length {length}")
            if record["schema_version"] != 3:
                record["errors"].append(f"schema_version={record['schema_version']}, expected 3")
            if not record["finalized"]:
                record["errors"].append("episode is not finalized")
            if task not in TASKS:
                record["errors"].append(f"task attribute is missing or unsupported: {task!r}")
            if "state" in handle and handle["state"].shape[0] == length and length:
                initial_state = handle["state"][0].astype(np.float64)
                record["initial_state"] = _json_value(initial_state) if np.isfinite(initial_state).all() else None

            for key in ("terminated", "truncated", "discontinuity", "discontinuity_kind"):
                dataset = _dataset(handle, key)
                if dataset is None or dataset.shape != (length,):
                    record["errors"].append(f"missing or misaligned {key}")
                elif dataset.dtype != np.dtype("uint8"):
                    record["errors"].append(f"{key} has dtype {dataset.dtype}; expected uint8")
            if all(key in handle for key in ("terminated", "truncated")):
                terminated = handle["terminated"][...]
                truncated = handle["truncated"][...]
                if np.any(terminated > 1) or np.any(truncated > 1):
                    record["errors"].append("terminated and truncated values must be binary")
                record["terminal_flag_overlap_count"] = int(np.count_nonzero((terminated != 0) & (truncated != 0)))
                if record["terminal_flag_overlap_count"]:
                    record["errors"].append("terminated and truncated are both set on a frame")
            if "goal_position" not in handle:
                record["warnings"].append("per-frame goal_position dataset missing; initial world goal will be used")
                goals = np.repeat(np.asarray(record.get("goal_position", [np.nan] * 3), dtype=np.float64)[None], length, axis=0)
            else:
                goals = handle["goal_position"][...]
                record["dataset_shapes"]["goal_position"] = {"shape": list(handle["goal_position"].shape), "dtype": str(handle["goal_position"].dtype)}
                if goals.shape != (length, 3):
                    record["errors"].append(f"goal_position has shape {goals.shape}; expected [{length},3]")
                    goals = np.full((length, 3), np.nan)

            finite = np.ones(length, dtype=bool)
            for key in ("state", "last_action", "history_actor", "actions/q_target"):
                dataset = _dataset(handle, key)
                if dataset is None or dataset.shape[0] != length:
                    finite[:] = False
                    continue
                field_finite = _finite_rows(dataset[...])
                record["nonfinite_frames"][key] = int((~field_finite).sum())
                finite &= field_finite
            goal_finite = _finite_rows(goals)
            record["nonfinite_frames"]["goal_position"] = int((~goal_finite).sum())
            finite &= goal_finite
            if length:
                initial_scene_valid = goal_finite[0]
                for key in ("state", "last_action", "history_actor"):
                    dataset = _dataset(handle, key)
                    initial_scene_valid &= dataset is not None and dataset.shape[0] == length and bool(np.isfinite(dataset[0]).all())
                if not initial_scene_valid:
                    record["errors"].append("initial frame is invalid for scene initialization or legal observation fields")
            record["valid_frames"] = int(finite.sum())
            record["invalid_frames"] = int(length - finite.sum())
            record["sequence_ranges"] = _ranges_with_gaps(finite)
            record["valid_frame_ranges"] = [list(span) for span in record["sequence_ranges"]]
            record["goal_position_changes"] = []
            if length > 1:
                changed = np.any(np.abs(np.diff(goals, axis=0)) > 1e-6, axis=1) & goal_finite[1:] & goal_finite[:-1]
                record["goal_position_changes"] = (np.flatnonzero(changed) + 1).astype(int).tolist()
            for key, bit in (("goal_change", 1), ("box_relocation", 2), ("forced_fall", 4)):
                if "discontinuity_kind" in handle:
                    values = handle["discontinuity_kind"][...].reshape(length, -1)
                    record.setdefault("discontinuity_kind_counts", {})[key] = int(np.count_nonzero(values & bit))
            for key in ("terminated", "truncated"):
                if key in handle:
                    record[f"{key}_count"] = int(np.asarray(handle[key][...]).astype(bool).sum())
            record["source_frame_count"] = length
            record["usable"] = not record["errors"] and record["valid_frames"] > 0
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        record["errors"].append(f"{type(exc).__name__}: {exc}")
    return record


def _scene_source_paths(record: dict[str, Any], dataset_root: Path, project_root: Path) -> dict[str, Any]:
    parameters = record.get("scene_parameters", {})
    task = record.get("task")
    raw_config = parameters.get("robot_config") or parameters.get("robot_config_path")
    raw_xml = parameters.get("robot_xml") or parameters.get("xml_path")
    raw_motion = parameters.get("motion_cache") or parameters.get("motion_cache_path")
    source_config = resolve_scene_path(raw_config, dataset_root, project_root, task=task, required=bool(raw_config))
    scene_xml = resolve_scene_path(raw_xml, dataset_root, project_root, task=task, required=bool(raw_xml))
    motion_cache = resolve_scene_path(raw_motion, dataset_root, project_root, task=task, required=bool(raw_motion))
    scene_dir = None
    for raw in (raw_config, raw_xml, raw_motion):
        if raw and f"/{task}/scenes/" in str(raw).replace("\\", "/"):
            marker = f"/{task}/scenes/"
            suffix = str(raw).replace("\\", "/").split(marker, 1)[1]
            scene_dir = (Path(task) / "scenes" / Path(suffix).parent).as_posix()
            break
    return {
        "robot_config": source_config,
        "robot_xml": scene_xml,
        "motion_cache": motion_cache,
        "scene_dir": scene_dir,
        "raw": {"robot_config": raw_config, "robot_xml": raw_xml, "motion_cache": raw_motion},
    }


def _has_training_section(path: str | None) -> bool:
    if not path:
        return False
    from omegaconf import OmegaConf

    value = OmegaConf.load(path)
    return value.get("training") is not None


def _match_joint_parameter(joint_name: str, values: dict[str, float], config_path: Path) -> float:
    matches = [(key, float(value)) for key, value in values.items() if key in joint_name]
    if not matches:
        raise ValueError(f"No PD parameter for joint {joint_name!r} in robot training config {config_path}")
    return max(matches, key=lambda item: len(item[0]))[1]


def _control_spec(
    record: dict[str, Any],
    dataset_root: Path,
    project_root: Path,
    cache: dict[str, tuple[dict[str, Any], Any, Path]],
) -> tuple[dict[str, Any], Any, Path]:
    scene = record["scene_paths"]
    source_config = scene.get("robot_config")
    if _has_training_section(source_config):
        training_config = Path(source_config).resolve()
    else:
        raise FileNotFoundError(
            "The saved robot_config must contain an explicit training control section; "
            f"cannot infer the teacher mapping from {source_config!r}"
        )
    parameters = record.get("scene_parameters", {})
    requested_clip = parameters.get("action_clip")
    cache_key = f"{training_config}:{requested_clip}"
    if cache_key in cache:
        return cache[cache_key]

    from humanoidverse.utils.robot_spec import load_robot_training_spec

    previous_cwd = Path.cwd()
    os.chdir(project_root)
    try:
        training = load_robot_training_spec(training_config)
    finally:
        os.chdir(previous_cwd)
    joints = list(training.robot.control_joint_names)
    defaults = [float(training.default_joint_angles[name]) for name in joints]
    kp = [_match_joint_parameter(name, training.stiffness, training_config) for name in joints]
    kd = [_match_joint_parameter(name, training.damping, training_config) for name in joints]
    effort = [float(value) for value in training.effort_limits]
    base_scale = [float(training.action_scale_overrides.get(name, training.action_scale)) for name in joints]
    target_scale = [scale * limit / gain for scale, limit, gain in zip(base_scale, effort, kp)]
    raw_limits = [training.robot.joint_ranges[name] for name in joints]
    if any(value is None for value in raw_limits):
        missing = [name for name, value in zip(joints, raw_limits) if value is None]
        raise ValueError(f"Robot training config {training_config} has no joint limits for {missing}")
    action_clip = float(training.action_clip_value if requested_clip is None else requested_clip)
    spec_dict = {
        "joint_names": joints,
        "defaults": defaults,
        "target_scale": target_scale,
        "limits": [[float(bound) for bound in value] for value in raw_limits],
        "kp": kp,
        "kd": kd,
        "effort": effort,
        "normalize_action_to": float(training.normalize_action_to),
        "action_clip": action_clip,
        "robot_config": str(training_config),
        "robot_xml": str(Path(training.robot.xml_path).resolve()),
        "action_scale": base_scale,
        "effort_limit_scale": float(training.effort_limit_scale),
    }
    numeric_values = np.asarray(
        defaults + target_scale + kp + kd + effort + [action_clip, training.normalize_action_to]
        + [bound for limits in spec_dict["limits"] for bound in limits],
        dtype=np.float64,
    )
    if not np.isfinite(numeric_values).all():
        raise ValueError(f"Non-finite control profile in {training_config}")
    if action_clip <= 0 or training.normalize_action_to <= 0 or any(value <= 0 for value in kp + effort + target_scale):
        raise ValueError(f"Invalid action scale, PD, or effort values in {training_config}")
    cached = (spec_dict, training, training_config)
    cache[cache_key] = cached
    return cached


class _Groups:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[b] = a


def _rounded_vector(value: Any) -> list[float] | None:
    if value is None:
        return None
    return np.round(np.asarray(value, dtype=np.float64).reshape(-1), 6).tolist()


def _physical_scene_hash(record: dict[str, Any]) -> str:
    parameters = record.get("scene_parameters", {})
    box = parameters.get("box_config", {})
    physical_box = {
        key: box[key]
        for key in ("half_size", "mass", "geom_pos", "geom_quat_wxyz", "sim2sim_box_friction", "sim2sim_box_condim")
        if key in box
    }
    payload = {
        "task": record["task"],
        "robot_position": _rounded_vector(record.get("initial_robot_position")),
        "robot_rotation": _rounded_vector(record.get("initial_robot_rotation")),
        "initial_state": _rounded_vector(record.get("initial_state")),
        "box_position": _rounded_vector(record.get("initial_box_position")),
        "box_rotation": _rounded_vector(record.get("initial_box_rotation")),
        "goal_position": _rounded_vector(record.get("goal_position")),
        "box_size": _rounded_vector(record.get("box_size")),
        "box_mass": record.get("box_mass"),
        "box_config": physical_box,
    }
    return _json_hash(payload)


def _scene_groups(records: list[dict[str, Any]]) -> list[list[int]]:
    groups = _Groups(len(records))
    by_task: dict[str, list[int]] = {task: [] for task in TASKS}
    for index, record in enumerate(records):
        by_task[record["task"]].append(index)
    for task, indexes in by_task.items():
        if not indexes:
            continue
        tags: dict[str, list[int]] = {}
        seeds = {records[index]["seed"] for index in indexes if records[index].get("seed_known") and records[index]["seed"] >= 0}
        if len(seeds) > 1:
            for index in indexes:
                record = records[index]
                if record.get("seed_known") and record["seed"] >= 0:
                    tags.setdefault(f"seed:{record['seed']}", []).append(index)
        scene_dirs = {records[index].get("scene_paths", {}).get("scene_dir") for index in indexes}
        scene_dirs.discard(None)
        if len(scene_dirs) > 1:
            for index in indexes:
                scene_dir = records[index].get("scene_paths", {}).get("scene_dir")
                if scene_dir is not None:
                    tags.setdefault(f"scene_dir:{scene_dir}", []).append(index)
        for index in indexes:
            tags.setdefault(f"physics:{_physical_scene_hash(records[index])}", []).append(index)
        for same_tag in tags.values():
            for other in same_tag[1:]:
                groups.union(same_tag[0], other)
    components: dict[int, list[int]] = {}
    for index in range(len(records)):
        components.setdefault(groups.find(index), []).append(index)
    result = list(components.values())
    for component in result:
        signature = sorted(records[index]["path"] for index in component)
        group_id = hashlib.sha256("\n".join(signature).encode("utf-8")).hexdigest()[:16]
        for index in component:
            records[index]["scene_group_id"] = group_id
            records[index]["scene_group_size"] = len(component)
    return result


def _episode_paths(dataset_root: Path) -> list[Path]:
    paths = []
    for path in dataset_root.rglob("*.h5"):
        try:
            with h5py.File(path, "r") as handle:
                task = _decode(handle.attrs.get("task", ""))
                if task in TASKS and "depth_mm" in handle:
                    paths.append(path)
                elif path.parent.name in TASKS and "state" in handle:
                    paths.append(path)
        except OSError:
            if path.parent.name in TASKS:
                paths.append(path)
    return sorted(paths)


def _split_targets(count: int) -> tuple[int, int, int]:
    val = int(math.floor(count / 9 + 0.5))
    test = int(math.floor(count / 9 + 0.5))
    train = count - val - test
    return train, val, test


def _assign_groups(records: list[dict[str, Any]], components: list[list[int]], seed: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    rng = random.Random(seed)
    for task in TASKS:
        task_components = [component for component in components if records[component[0]]["task"] == task]
        task_components.sort(key=lambda component: min(records[index]["path"] for index in component))
        rng.shuffle(task_components)
        total = sum(len(component) for component in task_components)
        target_train, target_val, target_test = _split_targets(total)
        if all(len(component) == 1 for component in task_components):
            assignment = ("train",) * target_train + ("val",) * target_val + ("test",) * target_test
            for component, split in zip(task_components, assignment):
                index = component[0]
                records[index]["split"] = split
                counts[f"{task}:{split}"] = counts.get(f"{task}:{split}", 0) + 1
            continue
        states: dict[tuple[int, int], tuple[str, ...]] = {(0, 0): ()}
        for component in task_components:
            size = len(component)
            next_states: dict[tuple[int, int], tuple[str, ...]] = {}
            for (val_count, test_count), assignment in states.items():
                options = (
                    ((val_count, test_count), "train"),
                    ((val_count + size, test_count), "val"),
                    ((val_count, test_count + size), "test"),
                )
                for state, split in options:
                    if state[0] + state[1] <= total and state not in next_states:
                        next_states[state] = assignment + (split,)
            states = next_states
        def score(state: tuple[int, int]) -> tuple[float, float]:
            val_count, test_count = state
            train_count = total - val_count - test_count
            actual = (train_count, val_count, test_count)
            target = (target_train, target_val, target_test)
            distance = sum(abs(got - want) for got, want in zip(actual, target))
            return float(distance), float(abs(val_count - target_val) + abs(test_count - target_test))
        best_score = min(score(state) for state in states)
        best_states = [state for state in states if score(state) == best_score]
        selected = rng.choice(best_states)
        assignment = states[selected]
        for component, split in zip(task_components, assignment):
            for index in component:
                records[index]["split"] = split
                counts[f"{task}:{split}"] = counts.get(f"{task}:{split}", 0) + 1
    return counts


def _build_manifest(dataset_root: Path, project_root: Path, seed: int) -> dict[str, Any]:
    source_paths = _episode_paths(dataset_root)
    records = [_audit_episode(path, dataset_root) for path in source_paths]
    usable = [record for record in records if record.get("usable")]
    control_cache: dict[str, tuple[dict[str, Any], Any, Path]] = {}
    control_hashes: dict[str, str] = {}
    for record in usable:
        record["scene_paths"] = _scene_source_paths(record, dataset_root, project_root)
        control_spec, _training, training_config = _control_spec(record, dataset_root, project_root, control_cache)
        record["scene_paths"]["robot_config"] = str(training_config)
        record["control_spec"] = control_spec
        record["control_spec_hash"] = _control_mapping_hash(control_spec)
        control_hashes[record["episode_id"]] = record["control_spec_hash"]
        if record["scene_paths"].get("robot_xml") is None:
            record["scene_paths"]["robot_xml"] = control_spec["robot_xml"]
    components = _scene_groups(usable)
    split_counts = _assign_groups(usable, components, seed)
    invalid = [record for record in records if not record.get("usable")]
    for record in invalid:
        record["split"] = None
    primary_control = usable[0]["control_spec"] if usable else None
    control_profiles = {
        control_hash: next(record["control_spec"] for record in usable if record["control_spec_hash"] == control_hash)
        for control_hash in sorted(set(control_hashes.values()))
    }
    all_data_hash = _json_hash([(record["path"], record["sha256"]) for record in records])
    task_summary: dict[str, Any] = {}
    for task in TASKS:
        task_records = [record for record in records if record.get("task") == task]
        task_summary[task] = {
            "files": len(task_records),
            "usable_episodes": sum(bool(record.get("usable")) for record in task_records),
            "source_frames": sum(int(record.get("length", 0)) for record in task_records),
            "valid_frames": sum(int(record.get("valid_frames", 0)) for record in task_records),
            "splits": {split: sum(record.get("split") == split for record in task_records) for split in SPLIT_NAMES},
            "scene_groups": len({record["scene_group_id"] for record in task_records if record.get("usable")}),
        }
    return {
        "schema_version": 1,
        "dataset_root": str(dataset_root),
        "project_root": str(project_root),
        "seed": int(seed),
        "tasks": list(TASKS),
        "command_schema": {
            "task_onehot_order": list(TASKS),
            "goal_xyz": {
                "source": "external goal_position in world coordinates",
                "frame": "initial robot heading",
                "definition": "inverse initial-heading yaw rotation applied to (goal_position_world - initial_robot_position_world)",
                "units": "m",
                "time_varying": "use each valid per-frame goal_position; repeat the record goal_position only when no sequence is stored",
                "carry_z": "preserve the transformed external goal Z component",
                "uses_object_current_position": False,
            },
        },
        "expected_source_frames_from_data_readme": 384259,
        "source_frames": sum(int(record.get("length", 0)) for record in records),
        "valid_frames": sum(int(record.get("valid_frames", 0)) for record in records),
        "dataset_sha256": all_data_hash,
        "control_spec": primary_control,
        "control_spec_hash": None if primary_control is None else _control_mapping_hash(primary_control),
        "control_profiles": control_profiles,
        "episodes": records,
        "audit_summary": {
            "files": len(records),
            "usable_episodes": len(usable),
            "excluded_episodes": len(invalid),
            "splits": split_counts,
            "tasks": task_summary,
            "actual_goal_changes": sum(len(record.get("goal_position_changes", [])) for record in records),
            "discontinuity_bits": {
                kind: sum(record.get("discontinuity_kind_counts", {}).get(kind, 0) for record in records)
                for kind in ("goal_change", "box_relocation", "forced_fall")
            },
        },
    }


def command_audit(args: argparse.Namespace) -> None:
    dataset_root = args.dataset_root.expanduser().resolve()
    project_root = (args.project_root or dataset_root.parent.parent).expanduser().resolve()
    manifest = _build_manifest(dataset_root, project_root, args.seed)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if _canonical_json(previous) != _canonical_json(manifest):
            raise FileExistsError(
                f"Refusing to replace a different fixed split manifest at {manifest_path}; choose a new output-dir"
            )
        reused = True
    else:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        reused = False
    print(json.dumps({"manifest": str(manifest_path), "reused": reused, **manifest["audit_summary"], "source_frames": manifest["source_frames"]}, ensure_ascii=False, indent=2))


def _record_path(record: dict[str, Any], dataset_root: str | Path) -> Path:
    path = Path(str(record["path"])).expanduser()
    return (path if path.is_absolute() else Path(dataset_root) / path).resolve()


def _manifest_data_hash(manifest: dict[str, Any]) -> str:
    entries = [
        (record.get("path"), record.get("source_sha256", record.get("sha256")))
        for record in manifest.get("episodes", manifest.get("records", []))
    ]
    return _json_hash(sorted(entries))


def _verify_inversion_record(record: dict[str, Any], dataset_root: str | Path) -> str:
    path = _record_path(record, dataset_root)
    actual = _sha256_file(path)
    expected = record.get("sha256") or record.get("source_sha256")
    if expected and actual != expected:
        raise ValueError(f"Episode data hash changed for {record['episode_id']}: {path}")
    with h5py.File(path, "r") as handle:
        if record.get("kind") == "dagger":
            if not bool(handle.attrs.get("finalized", 0)):
                raise ValueError(f"DAgger episode is not finalized: {path}")
            if int(handle.attrs.get("num_steps", -1)) != int(record["length"]):
                raise ValueError(f"DAgger episode length mismatch: {path}")
            source_dataset_hash = record.get("source_dataset_hash")
            if source_dataset_hash and str(_decode(handle.attrs.get("source_dataset_hash", ""))) != str(source_dataset_hash):
                raise ValueError(f"DAgger source dataset hash mismatch: {path}")
        elif not bool(record.get("usable", True)):
            raise ValueError(f"Source episode is not usable: {path}")
    return actual


def _load_inversion_episode(record: dict[str, Any], dataset_root: str | Path) -> dict[str, torch.Tensor]:
    path = _record_path(record, dataset_root)
    with h5py.File(path, "r") as source:
        state = source["state"][...]
        last_action = source["last_action"][...]
        history_actor = source["history_actor"][...]
        if "actions/q_target" in source:
            q_target = source["actions/q_target"][...]
        else:
            q_target = source["q_target"][...]
        length = len(state)
        discontinuity = source["discontinuity"][...] if "discontinuity" in source else np.zeros(length, dtype=np.uint8)
    if discontinuity.ndim > 1:
        discontinuity = discontinuity.reshape(length, -1).any(axis=1)
    valid = _finite_rows(state) & _finite_rows(last_action) & _finite_rows(history_actor) & _finite_rows(q_target)
    return {
        "state": torch.from_numpy(np.nan_to_num(np.asarray(state, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)),
        "last_action": torch.from_numpy(np.nan_to_num(np.asarray(last_action, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)),
        "history_actor": torch.from_numpy(np.nan_to_num(np.asarray(history_actor, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)),
        "q_target": torch.from_numpy(np.nan_to_num(np.asarray(q_target, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)),
        "valid_mask": torch.from_numpy(valid.astype(bool)),
        "discontinuity": torch.from_numpy(np.asarray(discontinuity, dtype=bool)),
    }


class _LatentWriter:
    def __init__(
        self,
        path: Path,
        record: dict[str, Any],
        length: int,
        source_hash: str,
        checkpoint_hash: str,
        control_hash: str,
        algorithm_hash: str,
        algorithm_config: dict[str, Any],
        manifest_hash: str,
        episode_batch_size: int,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.length = length
        self.pending: list[dict[str, Any]] = []
        algorithm_config_json = json.dumps(algorithm_config, sort_keys=True, separators=(",", ":"), allow_nan=False)
        required_attrs = {
            "episode_id": record["episode_id"],
            "task": record["task"],
            "split": record["split"],
            "source_sha256": source_hash,
            "checkpoint_hash": checkpoint_hash,
            "control_spec_hash": control_hash,
            "algorithm_hash": algorithm_hash,
            "algorithm_config_json": algorithm_config_json,
        }
        if path.exists():
            with h5py.File(path, "r") as completed:
                fields = ("frame_index", "optimized_z", "q_target_pred", "q_target_error", "latent_valid_mask", "stop_reason")
                if int(completed.attrs.get("valid_prefix", -1)) == length and all(
                    key in completed and completed[key].shape[0] == length for key in fields
                ):
                    for key, value in required_attrs.items():
                        if str(_decode(completed.attrs.get(key, ""))) != str(value):
                            raise ValueError(f"Cannot reuse {path}: {key} mismatch")
                    if not np.array_equal(completed["frame_index"][:], np.arange(length)):
                        raise ValueError(f"Latent frame indices are not aligned: {path}")
                    # Completed labels are immutable, including their execution metadata.
                    # DAgger extensions must not invalidate an existing checkpoint's label hashes.
                    self.prefix = length
                    self.handle = h5py.File(path, "r")
                    return
        self.handle = h5py.File(path, "a")
        if "valid_prefix" not in self.handle.attrs:
            if len(self.handle):
                raise ValueError(f"Incomplete latent file has no valid_prefix: {path}")
            for key, value in required_attrs.items():
                self.handle.attrs[key] = value
            self.handle.attrs["manifest_sha256_at_creation"] = manifest_hash
            self.handle.attrs["execution_episode_batch_size"] = episode_batch_size
            self.handle.attrs["length"] = length
            self.handle.attrs["kind"] = record.get("kind", "source")
            self.handle.attrs["valid_prefix"] = 0
            definitions = {
                "frame_index": ((), np.int64),
                "optimized_z": ((256,), np.float32),
                "q_target_pred": ((29,), np.float32),
                "q_target_error": ((), np.float32),
                "latent_valid_mask": ((), np.uint8),
                "stop_reason": ((), "S64"),
            }
            for key, (shape, dtype) in definitions.items():
                self.handle.create_dataset(
                    key,
                    shape=(0, *shape),
                    maxshape=(None, *shape),
                    chunks=(64, *shape) if shape else (64,),
                    compression="lzf",
                    dtype=dtype,
                )
            self.handle.flush()
        else:
            for key, value in required_attrs.items():
                stored = _decode(self.handle.attrs.get(key, ""))
                if str(stored) != str(value):
                    raise ValueError(f"Cannot resume {path}: {key} mismatch ({stored!r} != {value!r})")
            if int(self.handle.attrs.get("length", -1)) != length:
                raise ValueError(f"Cannot resume {path}: episode length changed")
            self.handle.attrs["execution_episode_batch_size"] = episode_batch_size
            prefix = int(self.handle.attrs.get("valid_prefix", 0))
            fields = ("frame_index", "optimized_z", "q_target_pred", "q_target_error", "latent_valid_mask", "stop_reason")
            if any(key not in self.handle for key in fields) and prefix:
                raise ValueError(f"Cannot resume {path}: latent schema is incomplete")
            definitions = {
                "frame_index": ((), np.int64),
                "optimized_z": ((256,), np.float32),
                "q_target_pred": ((29,), np.float32),
                "q_target_error": ((), np.float32),
                "latent_valid_mask": ((), np.uint8),
                "stop_reason": ((), "S64"),
            }
            for key in fields:
                if key not in self.handle:
                    shape, dtype = definitions[key]
                    self.handle.create_dataset(
                        key,
                        shape=(0, *shape),
                        maxshape=(None, *shape),
                        chunks=(64, *shape) if shape else (64,),
                        compression="lzf",
                        dtype=dtype,
                    )
            prefix = min(prefix, *(self.handle[key].shape[0] for key in fields))
            for key in fields:
                if self.handle[key].shape[0] != prefix:
                    self.handle[key].resize(prefix, axis=0)
            self.handle.attrs["valid_prefix"] = prefix
            self.handle.flush()
        self.prefix = int(self.handle.attrs["valid_prefix"])
        if self.prefix > length:
            raise ValueError(f"Cannot resume {path}: valid_prefix {self.prefix} exceeds episode length {length}")

    def last_finite_z(self) -> torch.Tensor | None:
        for index in range(self.prefix - 1, -1, -1):
            value = self.handle["optimized_z"][index]
            if np.isfinite(value).all():
                return torch.from_numpy(np.asarray(value, dtype=np.float32).copy())
        return None

    def append(self, frame: dict[str, Any]) -> None:
        self.pending.append(frame)
        if len(self.pending) >= 64:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        start = self.prefix
        stop = start + len(self.pending)
        fields = {
            "frame_index": np.asarray([row["frame_index"] for row in self.pending], dtype=np.int64),
            "optimized_z": np.stack([row["z"] for row in self.pending]).astype(np.float32),
            "q_target_pred": np.stack([row["q_target"] for row in self.pending]).astype(np.float32),
            "q_target_error": np.asarray([row["error"] for row in self.pending], dtype=np.float32),
            "latent_valid_mask": np.asarray([row["valid"] for row in self.pending], dtype=np.uint8),
            "stop_reason": np.asarray([str(row["stop_reason"]).encode("utf-8")[:64] for row in self.pending], dtype="S64"),
        }
        for key, values in fields.items():
            self.handle[key].resize(stop, axis=0)
            self.handle[key][start:stop] = values
        self.handle.attrs["valid_prefix"] = stop
        self.handle.flush()
        self.prefix = stop
        self.pending.clear()

    def close(self) -> None:
        self.flush()
        self.handle.close()


def _initial_z(bfm: Any, episode_id: str, frame_index: int, seed: int) -> torch.Tensor:
    token = f"{seed}:{episode_id}:{frame_index}".encode("utf-8")
    sample_seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "little") % (2**63 - 1)
    generator = torch.Generator(device=bfm.device).manual_seed(sample_seed)
    noise = torch.randn((1, 256), device=bfm.device, generator=generator)
    return bfm.project_z(noise).detach()[0]


def _summarize_inversion(
    records: list[dict[str, Any]],
    dataset_root: str | Path,
    output_dir: Path,
    checkpoint_hash: str,
    algorithm_config: dict[str, Any],
    episode_batch_size: int,
) -> dict[str, Any]:
    buckets: dict[str, dict[str, Any]] = {
        task: {
            "episodes": 0,
            "frames": 0,
            "source_valid_frames": 0,
            "latent_valid_frames": 0,
            "fit_q_frames": 0,
            "q_abs_sum": 0.0,
            "q_squared_sum": 0.0,
            "q_value_count": 0,
            "delta_z": [],
            "stop_reasons": {},
        }
        for task in TASKS
    }
    for record in records:
        bucket = buckets[record["task"]]
        source_path = _record_path(record, dataset_root)
        label_path = output_dir / record["task"] / f"{record['episode_id']}.h5"
        source_data = _load_inversion_episode(record, dataset_root)
        source_valid = source_data["valid_mask"].numpy()
        with h5py.File(label_path, "r") as labels:
            prefix = int(labels.attrs.get("valid_prefix", 0))
            length = int(record["length"])
            if prefix != length:
                raise ValueError(f"Cannot summarize incomplete labels for {record['episode_id']}: {prefix}/{length}")
            z = labels["optimized_z"][:prefix]
            prediction = labels["q_target_pred"][:prefix]
            fit_error = labels["q_target_error"][:prefix]
            latent_valid = labels["latent_valid_mask"][:prefix].astype(bool)
            reasons = [_decode(value).strip("\x00") for value in labels["stop_reason"][:prefix]]
        with h5py.File(source_path, "r") as source:
            if "actions/q_target" in source:
                target = source["actions/q_target"][...]
            else:
                target = source["q_target"][...]
        target_finite = _finite_rows(target)
        q_fit_mask = source_valid & target_finite & _finite_rows(prediction) & np.isfinite(fit_error)
        difference = prediction[q_fit_mask].astype(np.float64) - target[q_fit_mask].astype(np.float64)
        bucket["episodes"] += 1
        bucket["frames"] += length
        bucket["source_valid_frames"] += int(source_valid.sum())
        bucket["latent_valid_frames"] += int(latent_valid.sum())
        bucket["fit_q_frames"] += int(q_fit_mask.sum())
        bucket["q_abs_sum"] += float(np.abs(difference).sum())
        bucket["q_squared_sum"] += float(np.square(difference).sum())
        bucket["q_value_count"] += int(difference.size)
        finite_z = np.isfinite(z).all(axis=1) & source_valid
        adjacent = finite_z[1:] & finite_z[:-1]
        if adjacent.any():
            changes = np.linalg.norm(np.diff(z.astype(np.float64), axis=0), axis=-1)
            bucket["delta_z"].extend(changes[adjacent].tolist())
        for reason in reasons:
            bucket["stop_reasons"][reason] = bucket["stop_reasons"].get(reason, 0) + 1

    by_task: dict[str, Any] = {}
    for task, bucket in buckets.items():
        count = bucket.pop("q_value_count")
        delta = np.asarray(bucket.pop("delta_z"), dtype=np.float64)
        bucket["q_target_mae"] = bucket.pop("q_abs_sum") / count if count else None
        bucket["q_target_rmse"] = math.sqrt(bucket.pop("q_squared_sum") / count) if count else None
        bucket["latent_valid_ratio"] = (
            bucket["latent_valid_frames"] / bucket["source_valid_frames"]
            if bucket["source_valid_frames"] else None
        )
        bucket["delta_z_mean"] = float(delta.mean()) if delta.size else None
        bucket["delta_z_p95"] = float(np.percentile(delta, 95)) if delta.size else None
        by_task[task] = bucket
    total_count = sum(int(group["fit_q_frames"]) * 29 for group in by_task.values())
    total_abs = sum(
        float(group["q_target_mae"]) * int(group["fit_q_frames"]) * 29
        for group in by_task.values() if group["q_target_mae"] is not None
    )
    total_squared = sum(
        float(group["q_target_rmse"]) ** 2 * int(group["fit_q_frames"]) * 29
        for group in by_task.values() if group["q_target_rmse"] is not None
    )
    return {
        "checkpoint_hash": checkpoint_hash,
        "algorithm_hash": _json_hash(algorithm_config),
        "algorithm_config": algorithm_config,
        "episode_batch_size": episode_batch_size,
        "episodes": sum(group["episodes"] for group in by_task.values()),
        "frames": sum(group["frames"] for group in by_task.values()),
        "source_valid_frames": sum(group["source_valid_frames"] for group in by_task.values()),
        "latent_valid_frames": sum(group["latent_valid_frames"] for group in by_task.values()),
        "latent_valid_ratio": (
            sum(group["latent_valid_frames"] for group in by_task.values())
            / sum(group["source_valid_frames"] for group in by_task.values())
            if sum(group["source_valid_frames"] for group in by_task.values()) else None
        ),
        "q_target_mae": total_abs / total_count if total_count else None,
        "q_target_rmse": math.sqrt(total_squared / total_count) if total_count else None,
        "by_task": by_task,
    }


def command_invert(args: argparse.Namespace) -> None:
    from humanoidverse.agents.plbc.inversion import fit_latents
    from humanoidverse.agents.plbc.model import ActionMapping, FrozenBFM0

    manifest = load_manifest(args.manifest)
    episodes = manifest.get("episodes", manifest.get("records", []))
    records = [
        record for record in episodes
        if record.get("usable", True)
        and (record.get("split") in ("train", "val") or args.include_test and record.get("split") == "test")
    ]
    if not records:
        raise ValueError(f"Manifest has no episodes selected for inversion: {args.manifest}")
    bfm = FrozenBFM0(args.bfm0_model_dir, device=args.device)
    bfm.eval()
    checkpoint_hash = str(bfm.checkpoint_hash)
    if not (manifest.get("control_spec") or records[0].get("control_spec")):
        raise ValueError("Manifest is missing its control_spec; run prepare_plbc.py audit with the robot training config available")
    implementation_hashes = {
        "prepare_plbc.py": _sha256_file(Path(__file__).resolve()),
        "inversion.py": _sha256_file(_IBFM_ROOT / "humanoidverse/agents/plbc/inversion.py"),
        "model.py": _sha256_file(_IBFM_ROOT / "humanoidverse/agents/plbc/model.py"),
    }
    algorithm_config = {
        **INVERSION_CONFIG,
        "seed": int(args.seed),
        "implementation_sha256": implementation_hashes,
    }
    algorithm_hash = _json_hash(algorithm_config)
    manifest_hash = _sha256_file(Path(args.manifest).expanduser().resolve())
    manifest_data_hash = _manifest_data_hash(manifest)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    totals = {"episodes": len(records), "frames": 0, "source_valid_frames": 0, "latent_valid_frames": 0, "resumed_frames": 0}
    by_profile: dict[str, list[dict[str, Any]]] = {}
    profile_specs: dict[str, dict[str, Any]] = {}
    for record in records:
        spec = record.get("control_spec") or manifest["control_spec"]
        control_hash = _control_mapping_hash(spec)
        if record.get("control_spec_hash") and record["control_spec_hash"] != control_hash:
            raise ValueError(f"Manifest control_spec_hash mismatch for {record['episode_id']}")
        by_profile.setdefault(control_hash, []).append(record)
        profile_specs[control_hash] = spec

    for profile_index, (control_hash, profile_records) in enumerate(sorted(by_profile.items()), start=1):
        mapping = ActionMapping(profile_specs[control_hash], device=bfm.device)
        if _json_hash(mapping.config) != control_hash:
            raise ValueError("ActionMapping canonical control hash differs from the manifest")
        for batch_start in range(0, len(profile_records), args.episode_batch_size):
            batch_records = profile_records[batch_start : batch_start + args.episode_batch_size]
            states: list[dict[str, Any]] = []
            for record in batch_records:
                source_hash = _verify_inversion_record(record, manifest["dataset_root"])
                data = _load_inversion_episode(record, manifest["dataset_root"])
                length = int(record.get("length", len(data["state"])))
                output_path = output_dir / record["task"] / f"{record['episode_id']}.h5"
                writer = _LatentWriter(
                    output_path,
                    record,
                    length,
                    source_hash,
                    checkpoint_hash,
                    control_hash,
                    algorithm_hash,
                    algorithm_config,
                    manifest_hash,
                    args.episode_batch_size,
                )
                prefix = writer.prefix
                previous_z = writer.last_finite_z()
                if previous_z is not None:
                    previous_z = previous_z.to(device=bfm.device)
                else:
                    previous_z = _initial_z(bfm, record["episode_id"], 0, args.seed)
                state = {
                    "record": record,
                    "data": data,
                    "writer": writer,
                    "index": prefix,
                    "length": length,
                    "previous_z": previous_z,
                }
                states.append(state)
                totals["frames"] += length
                totals["source_valid_frames"] += int(data["valid_mask"].sum())
                totals["resumed_frames"] += prefix

            iterations = 0
            try:
                while any(state["index"] < state["length"] for state in states):
                    fit_slots: list[tuple[dict[str, Any], int, torch.Tensor]] = []
                    for state in states:
                        index = state["index"]
                        if index >= state["length"]:
                            continue
                        if bool(state["data"]["valid_mask"][index]):
                            fit_slots.append((state, index, state["previous_z"]))
                        else:
                            state["writer"].append({
                                "frame_index": index,
                                "z": state["previous_z"].detach().cpu().numpy(),
                                "q_target": np.zeros(29, dtype=np.float32),
                                "error": float("inf"),
                                "valid": False,
                                "stop_reason": "invalid_source_frame",
                            })
                            state["index"] += 1

                    results: list[dict[str, Any]] = []
                    if fit_slots:
                        observations = {
                            key: torch.stack([state["data"][key][index] for state, index, _ in fit_slots]).to(bfm.device)
                            for key in ("state", "last_action", "history_actor")
                        }
                        targets = torch.stack([state["data"]["q_target"][index] for state, index, _ in fit_slots]).to(bfm.device)
                        initial = torch.stack([value for _, _, value in fit_slots]).to(bfm.device)

                        batch_result = fit_latents(
                            bfm, observations, targets, mapping, initial,
                            max_steps=INVERSION_CONFIG["max_steps"],
                            dls_steps=INVERSION_CONFIG["dls_steps"],
                            tolerance=INVERSION_CONFIG["tolerance"],
                            lr=INVERSION_CONFIG["lr"],
                        )
                        results = [{
                            "z": batch_result["z"][index],
                            "q_target": batch_result["q_target"][index],
                            "error": batch_result["error"][index],
                            "valid": bool(batch_result["valid"][index]),
                            "stop_reason": batch_result["stop_reason"][index],
                        } for index in range(len(fit_slots))]

                        for (state, frame_index, _), result in zip(fit_slots, results):
                            z = result["z"].detach().float().reshape(-1)
                            q_target = result["q_target"].detach().float().reshape(-1)
                            error = float(torch.as_tensor(result["error"]).detach().float().cpu())
                            finite_best = z.shape == (256,) and q_target.shape == (29,) and np.isfinite(z.cpu().numpy()).all() and np.isfinite(q_target.cpu().numpy()).all() and math.isfinite(error)
                            fit_valid = bool(result["valid"]) and finite_best
                            z_out = np.nan_to_num(z.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
                            q_out = np.nan_to_num(q_target.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
                            if finite_best:
                                state["previous_z"] = z.detach()
                            else:
                                z_out = state["previous_z"].detach().cpu().numpy()
                            state["writer"].append({
                                "frame_index": frame_index,
                                "z": z_out,
                                "q_target": q_out,
                                "error": error if math.isfinite(error) else float("inf"),
                                "valid": fit_valid,
                                "stop_reason": result["stop_reason"],
                            })
                            state["index"] += 1
                    iterations += 1
                    if iterations % 64 == 0:
                        print(f"[invert] profile={profile_index}/{len(by_profile)} "
                              f"batch_frames={sum(state['index'] for state in states)}/"
                              f"{sum(state['length'] for state in states)}", flush=True)
            finally:
                for state in states:
                    state["writer"].flush()
                    totals["latent_valid_frames"] += int(state["writer"].handle["latent_valid_mask"][: state["writer"].prefix].sum())
                    state["writer"].close()
            committed = sum(state["writer"].prefix for state in states)
            print(
                f"[invert] profile {profile_index}/{len(by_profile)} episodes "
                f"{batch_start + 1}-{batch_start + len(batch_records)}/{len(profile_records)} "
                f"frames={sum(state['length'] for state in states)} committed={committed}"
            )

    summary = _summarize_inversion(
        records,
        manifest["dataset_root"],
        output_dir,
        checkpoint_hash,
        algorithm_config,
        args.episode_batch_size,
    )
    summary_path = output_dir / "plbcv0_inversion_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    bfm.audit()
    print(json.dumps({**totals, "dataset_sha256": manifest_data_hash, "checkpoint_hash": checkpoint_hash, "summary": str(summary_path)}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit", help="Audit source HDF5 episodes and write a fixed grouped split manifest")
    audit.add_argument("--dataset-root", type=Path, required=True)
    audit.add_argument("--output-dir", type=Path, required=True)
    audit.add_argument("--project-root", type=Path)
    audit.add_argument("--seed", type=int, default=4728)
    audit.set_defaults(function=command_audit)

    invert = subparsers.add_parser("invert", help="Fit frozen BFM0 latent labels for train and validation episodes")
    invert.add_argument("--manifest", type=Path, required=True)
    invert.add_argument("--bfm0-model-dir", type=Path, required=True)
    invert.add_argument("--output-dir", type=Path, required=True)
    invert.add_argument("--device", default="cuda")
    invert.add_argument("--episode-batch-size", type=int, default=8)
    invert.add_argument("--seed", type=int, default=4728)
    invert.add_argument("--include-test", action="store_true", help="Include test labels for an explicitly requested final diagnostic")
    invert.set_defaults(function=command_invert)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
