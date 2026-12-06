from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from humanoidverse.agents.pytree_utils import tree_numpy_to_tensor
from humanoidverse.envs.carry_observations import CARRY_HAND_CONTACT_DIM
from humanoidverse.utils.helpers import D435I_CONFIG


def preprocess_depth(depth_m: Any) -> torch.Tensor:
    """Meters [N,H,W] (or one [H,W] frame) to normalized NCHW depth."""
    config = D435I_CONFIG
    depth = torch.as_tensor(depth_m, dtype=torch.float32)
    single_frame = depth.ndim == 2
    depth = depth.reshape(-1, 1, *depth.shape[-2:])

    minimum = float(config["depth_clip_min_m"])
    maximum = float(config["depth_clip_max_m"])
    normalization = float(config["depth_normalization_max_m"])
    depth = torch.where(
        torch.isfinite(depth) & (depth > minimum),
        depth,
        torch.full_like(depth, maximum),
    )
    depth = F.interpolate(
        depth,
        size=tuple(int(size) for size in config["depth_output_size"]),
        mode="bilinear",
        align_corners=False,
    )
    depth = depth.clamp(minimum, maximum) / normalization
    return depth[0] if single_frame else depth.contiguous()


def _text(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


@dataclass
class _Lane:
    file: h5py.File
    relative_path: str
    task: str
    episode: str
    control_dt: float
    segments: list[tuple[int, int]]
    segment_index: int = 0
    cursor: int = 0
    reset_pending: bool = True
    segment_finished: bool = False
    invisible_age: float = 0.0
    previous_timestamp: float | None = None


class ObjectStateDataset:
    """Read-only sequential batches for object-state estimation.

    Goal-change bit 1 preserves recurrent history. Relocation bit 2 and forced-fall
    bit 4 start new offline physical segments at their flagged rows. These event
    flags are never returned as model inputs; online callers reset only on genuine
    episode or administrative resets.
    """

    def __init__(self, dataset_root: str | Path, split_dir: str | Path) -> None:
        self.dataset_root = Path(dataset_root).resolve()
        self.split_dir = Path(split_dir).resolve()
        self.camera_config = OmegaConf.to_container(D435I_CONFIG, resolve=True)
        with (self.split_dir / "split.json").open(encoding="utf-8") as stream:
            self.split_info = json.load(stream)

        self._paths: dict[str, list[tuple[str, Path]]] = {}
        seen: set[Path] = set()
        for split in ("train", "val", "test"):
            entries = [
                line.strip()
                for line in (self.split_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if entries != self.split_info["paths"][split]:
                raise ValueError(f"{split}.txt does not match split.json")
            paths = [(entry, (self.dataset_root / entry).resolve()) for entry in entries]
            for entry, path in paths:
                if path in seen:
                    raise ValueError(f"Duplicate episode across split lists: {entry}")
                seen.add(path)
            self._paths[split] = paths

        self._episode_metadata: dict[str, dict[str, Any]] = {}
        for paths in self._paths.values():
            for relative, path in paths:
                self._episode_metadata[relative] = self._inspect_episode(path, relative)

        self._normalization: dict[str, dict[str, list[float]]] | None = None

    @staticmethod
    def _inspect_episode(path: Path, relative: str) -> dict[str, Any]:
        with h5py.File(path, "r") as file:
            attrs = file.attrs
            steps = int(attrs["num_steps"])
            if int(attrs["schema_version"]) != 3 or int(attrs["finalized"]) != 1 or steps <= 0:
                raise ValueError(f"{relative}: expected a nonempty finalized schema-3 episode")
            fields = (
                "depth_mm", "state", "last_action", "object_context",
                "physical_contact", "visible", "timestamp", "discontinuity_kind",
            )
            if any(file[name].shape[0] != steps for name in fields):
                raise ValueError(f"{relative}: inconsistent episode lengths")
            return {
                "task": Path(relative).parts[0],
                "episode": _text(attrs["episode_id"]),
                "control_dt": float(attrs["control_dt"]),
            }

    def normalization_statistics(self) -> dict[str, dict[str, list[float]]]:
        """Return float64 streaming population statistics from train episodes only."""
        if self._normalization is not None:
            return self._normalization

        names = ("position", "linear_vel", "angular_vel")
        columns = {"position": slice(0, 3), "linear_vel": slice(9, 12), "angular_vel": slice(12, 15)}
        count = 0
        means = {name: np.zeros(3, dtype=np.float64) for name in names}
        m2 = {name: np.zeros(3, dtype=np.float64) for name in names}
        for relative, path in self._paths["train"]:
            with h5py.File(path, "r") as file:
                context = file["object_context"]
                for start in range(0, context.shape[0], 1024):
                    values = context[start : start + 1024]
                    n = values.shape[0]
                    for name in names:
                        chunk = values[:, columns[name]].astype(np.float64, copy=False)
                        chunk_mean = chunk.mean(axis=0)
                        chunk_m2 = np.square(chunk - chunk_mean).sum(axis=0)
                        if count == 0:
                            means[name] = chunk_mean
                            m2[name] = chunk_m2
                        else:
                            delta = chunk_mean - means[name]
                            total = count + n
                            m2[name] += chunk_m2 + np.square(delta) * (count * n / total)
                            means[name] += delta * (n / total)
                    count += n

        if count == 0:
            raise ValueError("The train split contains no valid frames")
        statistics = {}
        for name in names:
            std = np.sqrt(m2[name] / count)
            statistics[name] = {
                "mean": means[name].tolist(),
                "std": np.maximum(std, 1e-6).tolist(),
            }
        self._normalization = statistics
        return statistics

    def iter_batches(
        self,
        split: str,
        *,
        batch_size: int,
        chunk_length: int,
        shuffle: bool = False,
        seed: int = 4728,
    ) -> Iterator[dict[str, Any]]:
        if batch_size <= 0 or chunk_length <= 0:
            raise ValueError("batch_size and chunk_length must be positive")

        paths = list(self._paths[split])
        if shuffle and split == "train":
            np.random.default_rng(seed).shuffle(paths)
        lanes: list[_Lane | None] = [None] * batch_size
        next_episode = 0
        try:
            while True:
                for index, lane in enumerate(lanes):
                    if lane is not None and lane.segment_finished:
                        if lane.segment_index + 1 < len(lane.segments):
                            lane.segment_index += 1
                            lane.cursor = lane.segments[lane.segment_index][0]
                            lane.reset_pending = True
                            lane.segment_finished = False
                            lane.invisible_age = 0.0
                            lane.previous_timestamp = None
                        else:
                            lane.file.close()
                            lanes[index] = None
                            lane = None
                    if lane is None and next_episode < len(paths):
                        relative, path = paths[next_episode]
                        next_episode += 1
                        lanes[index] = self._open_lane(relative, path)
                if all(lane is None for lane in lanes):
                    break

                height, width = self.camera_config["height"], self.camera_config["width"]
                depth_mm = np.zeros((batch_size, chunk_length, height, width), dtype=np.uint16)
                states = np.zeros((batch_size, chunk_length, 64), dtype=np.float32)
                actions = np.zeros((batch_size, chunk_length, 29), dtype=np.float32)
                targets = {
                    "position": np.zeros((batch_size, chunk_length, 3), dtype=np.float32),
                    "rotation": np.zeros((batch_size, chunk_length, 6), dtype=np.float32),
                    "linear_vel": np.zeros((batch_size, chunk_length, 3), dtype=np.float32),
                    "angular_vel": np.zeros((batch_size, chunk_length, 3), dtype=np.float32),
                    "contact": np.zeros((batch_size, chunk_length, CARRY_HAND_CONTACT_DIM), dtype=np.float32),
                    "visibility": np.zeros((batch_size, chunk_length, 1), dtype=np.float32),
                }
                invisible_age = np.zeros((batch_size, chunk_length), dtype=np.float32)
                lengths = np.zeros(batch_size, dtype=np.int64)
                reset = np.zeros(batch_size, dtype=np.bool_)
                tasks = [""] * batch_size
                episodes = [""] * batch_size

                for index, lane in enumerate(lanes):
                    if lane is None:
                        continue
                    start, stop = lane.segments[lane.segment_index]
                    count = min(chunk_length, stop - lane.cursor)
                    end = lane.cursor + count
                    selection = slice(lane.cursor, end)
                    depth_mm[index, :count] = lane.file["depth_mm"][selection]
                    states[index, :count] = lane.file["state"][selection]
                    actions[index, :count] = lane.file["last_action"][selection]
                    context = lane.file["object_context"][selection]
                    targets["position"][index, :count] = context[:, 0:3]
                    targets["rotation"][index, :count] = context[:, 3:9]
                    targets["linear_vel"][index, :count] = context[:, 9:12]
                    targets["angular_vel"][index, :count] = context[:, 12:15]
                    targets["contact"][index, :count] = lane.file["physical_contact"][selection]
                    visible = lane.file["visible"][selection].astype(np.bool_, copy=False)
                    targets["visibility"][index, :count, 0] = visible.astype(np.float32)
                    timestamps = lane.file["timestamp"][selection]
                    for offset in range(count):
                        timestamp = float(timestamps[offset])
                        if not math.isfinite(timestamp):
                            raise ValueError(f"{lane.relative_path}: nonfinite timestamp")
                        interval = lane.control_dt
                        if lane.previous_timestamp is not None:
                            interval = timestamp - lane.previous_timestamp
                            if not math.isfinite(interval) or interval <= 0.0:
                                raise ValueError(f"{lane.relative_path}: timestamps must increase inside a physical segment")
                        if visible[offset]:
                            lane.invisible_age = 0.0
                        else:
                            lane.invisible_age += interval
                        invisible_age[index, offset] = lane.invisible_age
                        lane.previous_timestamp = timestamp

                    lengths[index] = count
                    reset[index] = lane.reset_pending
                    lane.reset_pending = False
                    tasks[index] = lane.task
                    episodes[index] = lane.episode
                    lane.cursor = end
                    lane.segment_finished = end == stop

                depth = preprocess_depth(
                    torch.from_numpy(depth_mm).to(torch.float32).div_(1000.0).reshape(
                        batch_size * chunk_length, height, width
                    )
                ).reshape(batch_size, chunk_length, 1, *self.camera_config["depth_output_size"])
                yield tree_numpy_to_tensor({
                    "depth": depth,
                    "state": states,
                    "last_action": actions,
                    "proprio": np.concatenate((states, actions), axis=-1),
                    "targets": targets,
                    "mask": np.arange(chunk_length)[None, :] < lengths[:, None],
                    "lengths": lengths,
                    "reset": reset,
                    "tasks": tuple(tasks),
                    "episodes": tuple(episodes),
                    "invisible_age": invisible_age,
                })
        finally:
            for lane in lanes:
                if lane is not None:
                    lane.file.close()

    def _open_lane(self, relative: str, path: Path) -> _Lane:
        file = h5py.File(path, "r")
        try:
            kinds = file["discontinuity_kind"][:]
            steps = len(kinds)
            cuts = [int(index) for index in np.flatnonzero((kinds & 6) != 0) if index > 0]
            starts = [0, *cuts]
            ends = [*cuts, steps]
            segments = [(start, end) for start, end in zip(starts, ends) if end > start]
            metadata = self._episode_metadata[relative]
            return _Lane(
                file=file,
                relative_path=relative,
                task=metadata["task"],
                episode=metadata["episode"],
                control_dt=metadata["control_dt"],
                segments=segments,
                cursor=segments[0][0],
            )
        except Exception:
            file.close()
            raise

