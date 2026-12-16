"""Episode loading and sampling helpers for PL-BC v0."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import Dataset
from humanoidverse.utils.helpers import D435I_CONFIG

TASKS = ("push_box", "carry_box", "kick_box")
DEPTH_SIZE = (int(D435I_CONFIG.height), int(D435I_CONFIG.width))
DEPTH_OUTPUT_SIZE = tuple(int(value) for value in D435I_CONFIG.depth_output_size)


@lru_cache(maxsize=1)
def _bfm0_robot():
    folder = Path(__file__).resolve().parents[2] / "config/robot/g1"
    return OmegaConf.merge(
        OmegaConf.load(folder / "g1_29dof_hard_waist.yaml").robot,
        OmegaConf.load(folder / "g1_29dof_bfm_zero.yaml").robot,
    )


def bfm0_control_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Keep the recorded scene and joint limits, use the frozen Actor's actuators."""
    robot = _bfm0_robot()
    joints = spec["joint_names"]
    if joints != list(robot.dof_names):
        raise ValueError("Recorded joint order differs from BFM0")
    control = robot.control

    def gains(values):
        return [float(values[name.removeprefix("left_").removeprefix("right_").removesuffix("_joint")])
                for name in joints]

    scale = float(control.action_scale)
    kp = gains(control.stiffness)
    effort = list(robot.dof_effort_limit_list)
    return {
        **spec,
        "profile": "g1_29dof_bfm_zero",
        "kp": kp,
        "kd": gains(control.damping),
        "effort": effort,
        "action_scale": [scale] * len(joints),
        "target_scale": [scale * limit / gain for limit, gain in zip(effort, kp)],
        "armature": list(robot.dof_armature_list),
        "frictionloss": list(robot.dof_joint_friction_list),
    }


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Read a frozen PL-BC manifest and add the `records` compatibility alias."""
    manifest_path = Path(path).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["manifest_path"] = str(manifest_path)
    manifest.setdefault("episodes", manifest.get("records", []))
    manifest["records"] = manifest["episodes"]
    if "dataset_root" in manifest:
        manifest["dataset_root"] = str(Path(manifest["dataset_root"]).expanduser().resolve())
    if "project_root" in manifest:
        manifest["project_root"] = str(Path(manifest["project_root"]).expanduser().resolve())
    return manifest


def preprocess_depth(depth_mm: torch.Tensor) -> torch.Tensor:
    """Apply the D435i millimeter-to-model-depth transform used by the runtime."""
    depth = torch.as_tensor(depth_mm)
    if tuple(depth.shape[-2:]) != DEPTH_SIZE:
        raise ValueError(f"Expected raw D435i depth [...,72,128], got {tuple(depth.shape)}")
    depth_float = depth.to(torch.float32).div_(1000.0)
    depth_float = torch.where(
        depth == 0,
        torch.full_like(depth_float, float(D435I_CONFIG.depth_clip_max_m)),
        depth_float,
    )
    leading = depth_float.shape[:-2]
    resized = F.interpolate(
        depth_float.reshape(-1, 1, *DEPTH_SIZE),
        size=DEPTH_OUTPUT_SIZE,
        mode="bilinear",
        align_corners=False,
    )
    depth_min = float(D435I_CONFIG.depth_clip_min_m)
    depth_max = float(D435I_CONFIG.depth_clip_max_m)
    depth_norm = float(D435I_CONFIG.depth_normalization_max_m)
    return resized.clamp_(depth_min, depth_max).div_(depth_norm).reshape(*leading, 1, *DEPTH_OUTPUT_SIZE)


def encode_depth_mm(depth_m: np.ndarray) -> np.ndarray:
    """Encode metric depth with the ObjectStateRecorder uint16-mm convention."""
    depth = np.asarray(depth_m)
    valid = np.isfinite(depth) & (depth > 0)
    encoded = np.zeros(depth.shape, dtype=np.uint16)
    if valid.any():
        millimeters = np.floor(depth[valid].astype(np.float64) * 1000.0)
        encoded[valid] = np.clip(millimeters, 1, np.iinfo(np.uint16).max).astype(np.uint16)
    return encoded


def resolve_scene_path(
    raw_path: str | Path | None,
    dataset_root: str | Path,
    project_root: str | Path,
    *,
    task: str | None = None,
    required: bool = False,
) -> str | None:
    """Resolve saved run paths, including paths rooted in the former Carry dataset."""
    if raw_path is None or str(raw_path).strip() == "":
        return None
    raw_text = str(raw_path).replace("\\", "/")
    dataset_root = Path(dataset_root).expanduser().resolve()
    project_root = Path(project_root).expanduser().resolve()
    raw = Path(raw_text).expanduser()
    candidates: list[Path] = []
    if task:
        scene_marker = f"/{task}/scenes/"
        if scene_marker in raw_text:
            suffix = raw_text.split(scene_marker, 1)[1]
            candidates.append(dataset_root / task / "scenes" / Path(suffix))
    if "/ibfm/" in raw_text:
        candidates.append(project_root / Path(raw_text.split("/ibfm/", 1)[1]))
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend((project_root / raw, dataset_root / raw))
    unique = list(dict.fromkeys(path.resolve() for path in candidates))
    for candidate in unique:
        if candidate.exists():
            return str(candidate)
    if required:
        attempted = ", ".join(str(path) for path in unique)
        raise FileNotFoundError(f"Cannot resolve scene path {raw_path!r}; checked: {attempted}")
    return str(unique[0]) if unique else None


def _episode_path(record: dict[str, Any], dataset_root: str | Path) -> Path:
    path = Path(str(record["path"])).expanduser()
    if not path.is_absolute():
        path = Path(dataset_root).expanduser() / path
    return path.resolve()


def _vector(value: Any, width: int, field: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32).reshape(-1)
    if result.shape != (width,):
        raise ValueError(f"{field} must contain {width} values, got {result.shape}")
    return result


def _goal_in_initial_heading(record: dict[str, Any], goal: np.ndarray | None = None) -> np.ndarray:
    position = _vector(record["initial_robot_position"], 3, "initial_robot_position")
    rotation = _vector(record["initial_robot_rotation"], 4, "initial_robot_rotation")
    if goal is None:
        goal = _vector(record["goal_position"], 3, "goal_position")
    else:
        goal = np.asarray(goal, dtype=np.float32)
    w, x, y, z = rotation
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = math.cos(yaw), math.sin(yaw)
    delta = goal - position
    return np.asarray((c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1], delta[2]), dtype=np.float32)


def _latent_file(latent_dir: str | Path, record: dict[str, Any]) -> Path:
    if record.get("latent_path"):
        path = Path(str(record["latent_path"]))
        return path if path.is_absolute() else Path(latent_dir) / path
    return Path(latent_dir) / str(record["task"]) / f"{record['episode_id']}.h5"


def _finite_rows(array: np.ndarray) -> np.ndarray:
    return np.isfinite(array).reshape(array.shape[0], -1).all(axis=1)


def read_episode(
    record: dict[str, Any],
    dataset_root: str | Path,
    latent_dir: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Read one source episode and its optional offline latent labels."""
    path = _episode_path(record, dataset_root)
    kind = record.get("kind", "source")
    with h5py.File(path, "r") as source:
        if kind == "dagger":
            depth_mm = source["depth_mm"][...]
            state = source["state"][...]
            last_action = source["last_action"][...]
            history_actor = source["history_actor"][...]
            command = source["command"][...]
            q_target = source["actions/q_target"][...] if "actions/q_target" in source else source["q_target"][...]
            length = len(state)
            discontinuity = source["discontinuity"][...] if "discontinuity" in source else np.zeros(length, np.uint8)
            discontinuity_kind = source["discontinuity_kind"][...] if "discontinuity_kind" in source else np.zeros(length, np.uint8)
            terminated = source["terminated"][...] if "terminated" in source else np.zeros(length, np.uint8)
            truncated = source["truncated"][...] if "truncated" in source else np.zeros(length, np.uint8)
            if command.shape != (length, 6):
                raise ValueError(f"DAgger command must be [{length},6]: {path}")
        else:
            depth_mm = source["depth_mm"][...]
            state = source["state"][...]
            last_action = source["last_action"][...]
            history_actor = source["history_actor"][...]
            q_target = source["actions/q_target"][...]
            length = len(state)
            discontinuity = source["discontinuity"][...]
            discontinuity_kind = source["discontinuity_kind"][...]
            terminated = source["terminated"][...]
            truncated = source["truncated"][...]
            task = str(record["task"])
            goal_sequence = (
                source["goal_position"][...]
                if "goal_position" in source
                else np.repeat(_vector(record["goal_position"], 3, "goal_position")[None], length, axis=0)
            )
            if goal_sequence.shape != (length, 3):
                raise ValueError(f"goal_position must be [{length},3]: {path}")
            command = np.zeros((length, 6), dtype=np.float32)
            command[:, TASKS.index(task)] = 1.0
            command[:, 3:] = np.stack([_goal_in_initial_heading(record, goal) for goal in goal_sequence])

        if len(depth_mm) != length:
            raise ValueError(f"Depth length does not match state length: {path}")
        if record.get("length") is not None and int(record["length"]) != length:
            raise ValueError(f"Manifest length mismatch for {record['episode_id']}: {record['length']} != {length}")
        if discontinuity.ndim > 1:
            discontinuity = discontinuity.reshape(length, -1).any(axis=1)
        if discontinuity_kind.ndim > 1:
            discontinuity_kind = np.bitwise_or.reduce(discontinuity_kind.reshape(length, -1), axis=1)
        if terminated.ndim > 1:
            terminated = terminated.reshape(length, -1).any(axis=1)
        if truncated.ndim > 1:
            truncated = truncated.reshape(length, -1).any(axis=1)

        valid_mask = (
            _finite_rows(state)
            & _finite_rows(last_action)
            & _finite_rows(history_actor)
            & _finite_rows(q_target)
            & _finite_rows(command)
        )
        if kind != "dagger":
            valid_mask &= _finite_rows(goal_sequence)

    state = np.nan_to_num(np.asarray(state, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    last_action = np.nan_to_num(np.asarray(last_action, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    history_actor = np.nan_to_num(np.asarray(history_actor, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    q_target = np.nan_to_num(np.asarray(q_target, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    command = np.nan_to_num(np.asarray(command, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    z_star = np.zeros((length, 256), dtype=np.float32)
    latent_mask = np.zeros(length, dtype=np.uint8)
    if latent_dir is not None:
        label_path = _latent_file(latent_dir, record)

        with h5py.File(label_path, "r") as labels:
            expected_source_hash = record.get("sha256") or record.get("source_sha256", "")
            if labels.attrs.get("source_sha256", "") != expected_source_hash:
                raise ValueError(f"Latent source hash mismatch for {record['episode_id']}: {label_path}")
            prefix = int(labels.attrs.get("valid_prefix", 0))
            stored_z = labels["optimized_z"][:prefix]
            stored_mask = labels["latent_valid_mask"][:prefix].astype(bool)
            finite_z = np.isfinite(stored_z).all(axis=1)
            latent_mask[:prefix] = stored_mask & finite_z & valid_mask[:prefix]
            z_star[:prefix] = np.nan_to_num(stored_z, nan=0.0, posinf=0.0, neginf=0.0)
        if prefix != length:
            raise ValueError(f"Latent labels are incomplete for {record['episode_id']}: {prefix}/{length}")

    arrays = {
        "depth": preprocess_depth(torch.from_numpy(depth_mm.astype(np.uint16, copy=False))),
        "state": torch.from_numpy(np.asarray(state, dtype=np.float32)),
        "last_action": torch.from_numpy(np.asarray(last_action, dtype=np.float32)),
        "history_actor": torch.from_numpy(np.asarray(history_actor, dtype=np.float32)),
        "command": torch.from_numpy(np.asarray(command, dtype=np.float32)),
        "q_target": torch.from_numpy(np.asarray(q_target, dtype=np.float32)),
        "z_star": torch.from_numpy(z_star),
        "latent_mask": torch.from_numpy(latent_mask.astype(np.bool_)),
        "valid_mask": torch.from_numpy(valid_mask.astype(np.bool_)),
        "discontinuity": torch.from_numpy(np.asarray(discontinuity, dtype=np.uint8)),
        "discontinuity_kind": torch.from_numpy(np.asarray(discontinuity_kind, dtype=np.uint8)),
        "terminated": torch.from_numpy(np.asarray(terminated, dtype=np.bool_)),
        "truncated": torch.from_numpy(np.asarray(truncated, dtype=np.bool_)),
    }
    return arrays


class EpisodeDataset(Dataset):
    """Fixed sequence windows, split by episode and balanced across tasks for training."""

    def __init__(
        self,
        manifest: dict[str, Any] | str | Path,
        split: str,
        latent_dir: str | Path | None = None,
        sequence_length: int = 128,
        burn_in: int = 32,
    ) -> None:
        if isinstance(manifest, (str, Path)):
            manifest = load_manifest(manifest)
        if split == "validation":
            split = "val"
        if sequence_length <= 0 or burn_in < 0:
            raise ValueError(f"Invalid sequence_length={sequence_length}, burn_in={burn_in}")
        self.manifest = manifest
        self.split = split
        self.dataset_root = manifest["dataset_root"]
        self.latent_dir = latent_dir
        self.sequence_length = int(sequence_length)
        self.burn_in = int(burn_in)
        if self.burn_in >= self.sequence_length:
            raise ValueError(f"burn_in must be smaller than sequence_length, got {burn_in}/{sequence_length}")
        self.total_length = self.sequence_length
        episodes = manifest.get("episodes", manifest.get("records", []))
        selected = [
            record for record in episodes
            if record.get("split") == split
        ]
        self.records = selected
        self._cache: dict[int, dict[str, torch.Tensor]] = {}
        task_blocks: dict[str, list[tuple[int, int, int, int, int, int]]] = {task: [] for task in TASKS}
        for record_index, record in enumerate(selected):
            ranges = record.get("sequence_ranges")
            if ranges is None:
                arrays = read_episode(record, self.dataset_root, latent_dir)
                ranges = _sequence_ranges(arrays["valid_mask"].numpy())
            for start, stop in ranges:
                loss_start = int(start)
                first = True
                while loss_start < int(stop):
                    context = 0 if first else min(self.burn_in, loss_start - int(start))
                    loss_count = min(self.sequence_length - context, int(stop) - loss_start)
                    loss_stop = loss_start + loss_count
                    window_start = loss_start - context
                    task_blocks[record["task"]].append(
                        (record_index, window_start, loss_start, loss_stop, int(start), context)
                    )
                    loss_start = loss_stop
                    first = False
        if split == "train":
            nonempty = [blocks for blocks in task_blocks.values() if blocks]
            if not nonempty:
                raise ValueError("Training split has no valid PL-BC sequences")
            target_count = max(map(len, nonempty))
            self.samples = []
            for task in TASKS:
                blocks = task_blocks[task]
                if not blocks:
                    raise ValueError(f"Training split has no usable episodes for task {task}")
                repeats = math.ceil(target_count / len(blocks))
                self.samples.extend((blocks * repeats)[:target_count])
        else:
            self.samples = [block for task in TASKS for block in task_blocks[task]]
            if not self.samples:
                raise ValueError(f"Split {split!r} has no valid PL-BC sequences")

    def __len__(self) -> int:
        return len(self.samples)

    def record_for_index(self, index: int) -> dict[str, Any]:
        return self.records[self.samples[index][0]]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record_index, window_start, loss_start, loss_stop, range_start, context = self.samples[index]
        arrays = self._cache.get(record_index)
        if arrays is None:
            arrays = read_episode(self.records[record_index], self.dataset_root, self.latent_dir)
            self._cache[record_index] = arrays
        take_start = window_start
        take_stop = loss_stop
        right_pad = self.total_length - (take_stop - take_start)
        output: dict[str, torch.Tensor] = {}
        for key, value in arrays.items():
            width_shape = (self.total_length, *value.shape[1:])
            window = torch.zeros(width_shape, dtype=value.dtype)
            copied_start = 0
            copied_stop = copied_start + (take_stop - take_start)
            window[copied_start:copied_stop] = value[take_start:take_stop]
            output[key] = window
        valid = output["valid_mask"]
        loss_mask = torch.zeros(self.total_length, dtype=torch.bool)
        loss_offset = context
        loss_count = max(0, loss_stop - loss_start)
        loss_mask[loss_offset : loss_offset + loss_count] = valid[loss_offset : loss_offset + loss_count]
        output["loss_mask"] = loss_mask
        if right_pad:
            output["valid_mask"][copied_stop:] = False
        output["loss_mask"][context + loss_count :] = False
        output["record_index"] = torch.tensor(record_index, dtype=torch.long)
        output["length"] = torch.tensor(take_stop - take_start, dtype=torch.long)
        output["burn_length"] = torch.tensor(context, dtype=torch.long)
        return output


def _sequence_ranges(valid_mask: np.ndarray, discontinuity: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Return valid spans; discontinuity remains diagnostic and never resets recurrent state."""
    valid = np.asarray(valid_mask, dtype=bool)
    ranges: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_valid in enumerate(valid):
        if not is_valid:
            if start is not None:
                ranges.append((start, index))
                start = None
            continue
        if start is None:
            start = index
    if start is not None:
        ranges.append((start, len(valid)))
    return ranges
