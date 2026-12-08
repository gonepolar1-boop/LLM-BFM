"""Streaming, episode-ordered access to the audited object-state dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from humanoidverse.utils.torch_utils import calc_heading_quat_inv, quat_rotate


_TASKS = ("push_box", "carry_box", "kick_box")
_STATE_DIM, _ACTION_DIM, _HISTORY_DIM, _LATENT_DIM = 64, 29, 372, 256


@dataclass
class _Episode:
    path: Path
    relpath: str
    task: str
    episode_id: str
    length: int
    label_path: Path | None
    command: np.ndarray
    reset_indices: np.ndarray
    cursor: int = 0


@lru_cache(maxsize=1)
def _depth_config() -> tuple[float, float, float, tuple[int, int]]:
    """Read the shared D435i config once per process."""
    config_path = Path(__file__).resolve().parents[1] / "humanoidverse/config/sensors/d435i.yaml"
    cfg = OmegaConf.load(config_path)
    return (
        float(cfg.depth_clip_min_m),
        float(cfg.depth_clip_max_m),
        float(cfg.depth_normalization_max_m),
        tuple(int(value) for value in cfg.depth_output_size),
    )


def preprocess_depth(depth_mm: np.ndarray) -> torch.Tensor:
    """Convert [T,72,128] uint16 mm into normalized [T,1,36,64] depth."""
    clip_min, clip_max, normalization_max, output_size = _depth_config()
    depth = torch.as_tensor(depth_mm, dtype=torch.float32) / 1000.0
    depth = torch.where(torch.isfinite(depth) & (depth > clip_min), depth, clip_max)
    depth = F.interpolate(depth.unsqueeze(1), size=output_size, mode="bilinear", align_corners=False)
    return (depth.clamp(clip_min, clip_max) / normalization_max).contiguous()


def make_goal_command(
    task: str,
    goal_world: Sequence[float],
    reset_position: Sequence[float],
    reset_quat_wxyz: Sequence[float],
) -> np.ndarray:
    """Compile task one-hot + reset-heading-frame goal displacement once.

    This models an upstream command provider receiving a world-frame goal and
    the known episode-start pose. It uses yaw only (z-up). The reset quaternion
    arrives from HDF5 in WXYZ order and is explicitly converted to the
    repository helpers' XYZW convention; runtime root/object state is not used.
    """
    if task not in _TASKS:
        raise ValueError(f"unknown task: {task}")
    goal = np.asarray(goal_world, dtype=np.float32)
    position = np.asarray(reset_position, dtype=np.float32)
    quat_wxyz = np.asarray(reset_quat_wxyz, dtype=np.float32)
    if goal.shape != (3,) or position.shape != (3,) or quat_wxyz.shape != (4,):
        raise ValueError("goal/reset position must be 3-vectors and reset quaternion a WXYZ 4-vector")
    if not (np.isfinite(goal).all() and np.isfinite(position).all() and np.isfinite(quat_wxyz).all()):
        raise ValueError("goal/reset pose must contain only finite values")
    quat_xyzw = torch.as_tensor(np.concatenate((quat_wxyz[1:], quat_wxyz[:1])).copy()).reshape(1, 4)
    delta_world = torch.as_tensor(goal - position).reshape(1, 3)
    heading_inv_xyzw = calc_heading_quat_inv(quat_xyzw, w_last=True)
    displacement_local = quat_rotate(heading_inv_xyzw, delta_world, w_last=True)[0].numpy()
    command = np.zeros(6, dtype=np.float32)
    command[_TASKS.index(task)] = 1.0
    command[3:] = displacement_local
    return command


class StudentSequenceDataset:
    """Stream TBPTT batches without crossing or reordering an episode.

    ``label_root`` optionally points to finalized Reward-z/Teacher-relabel HDF5
    sidecars. Without it, the original HDF5 z/action/prompt are returned; z is
    kept top-level and is never included in ``observation``. Stored HDF5 commands
    take precedence and may vary by frame; otherwise commands are zero by default.
    Use ``commands_by_task`` for externally authored displacements,
    or ``episode_goal_commands=True`` to compile a fixed frame-zero goal from
    the known reset pose. That option models an upstream simulator command
    provider, not a live pose estimator or real-robot validation.
    """

    def __init__(
        self,
        dataset_root: str | Path,
        split_dir: str | Path,
        split: str,
        label_root: str | Path | None = None,
        commands_by_task: Mapping[str, Sequence[float]] | None = None,
        episode_goal_commands: bool = False,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.split_dir = Path(split_dir).expanduser().resolve()
        self.split = split
        self.label_root = Path(label_root).expanduser().resolve() if label_root is not None else None
        if episode_goal_commands and commands_by_task is not None:
            raise ValueError("episode_goal_commands and commands_by_task are separate command sources")
        self.episode_goal_commands = episode_goal_commands
        if self.label_root is not None:
            manifest = json.loads((self.label_root / "manifest.json").read_text())
            if not manifest.get("valid_for_training", True):
                raise ValueError(f"Reward label version was marked invalid: {self.label_root}")
        self.commands_by_task = self._validate_commands(commands_by_task)
        self.episode_paths = self._load_split()

    def __len__(self) -> int:
        return len(self.episode_paths)

    @staticmethod
    def _validate_commands(
        commands_by_task: Mapping[str, Sequence[float]] | None,
    ) -> dict[str, np.ndarray] | None:
        if commands_by_task is None:
            return None
        if set(commands_by_task) != set(_TASKS):
            raise ValueError(f"commands_by_task must define exactly {_TASKS}")
        commands: dict[str, np.ndarray] = {}
        for task in _TASKS:
            value = np.asarray(commands_by_task[task], dtype=np.float32)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"command for {task} must be a finite 3D displacement")
            commands[task] = value
        return commands

    def _load_split(self) -> list[str]:
        with (self.split_dir / "split.json").open("r", encoding="utf-8") as stream:
            paths_by_split = json.load(stream)["paths"]
        normalized: dict[str, list[str]] = {}
        for name in ("train", "val", "test"):
            paths: list[str] = []
            for value in paths_by_split[name]:
                relpath = str(value).replace("\\", "/")
                path = Path(relpath)
                if path.is_absolute() or ".." in path.parts or len(path.parts) != 2:
                    raise ValueError(f"invalid relative episode path: {relpath}")
                if path.parts[0] not in _TASKS or path.suffix != ".h5":
                    raise ValueError(f"invalid episode path in split: {relpath}")
                paths.append(relpath)
            if len(paths) != len(set(paths)):
                raise ValueError(f"duplicate episode in {name} split")
            normalized[name] = paths
        all_paths = [path for paths in normalized.values() for path in paths]
        if len(all_paths) != len(set(all_paths)):
            raise ValueError("episode leakage across train/val/test split paths")
        return normalized[self.split]

    def _make_episode(self, relpath: str) -> _Episode:
        path = (self.dataset_root / relpath).resolve()
        if not path.is_relative_to(self.dataset_root) or not path.is_file():
            raise FileNotFoundError(path)
        task = Path(relpath).parts[0]
        with h5py.File(path, "r") as h5:
            length = int(h5["state"].shape[0])
            if length <= 0:
                raise ValueError(f"Empty episode cannot be used for training: {path}")
            if int(h5.attrs["finalized"]) != 1 or int(h5.attrs["num_steps"]) != length:
                raise ValueError(f"Incomplete episode cannot be used for training: {path}")
            command = np.broadcast_to(self._command(task), (length, 6)).copy()
            if "command" in h5:
                stored_command = np.asarray(h5["command"], dtype=np.float32)
                if stored_command.shape == (6,):
                    command = np.broadcast_to(stored_command, (length, 6)).copy()
                elif stored_command.shape == (length, 6):
                    command = stored_command
                else:
                    raise ValueError(f"Invalid command shape in {path}: {stored_command.shape}")
            elif self.episode_goal_commands:
                episode_command = make_goal_command(
                    task,
                    h5["goal_position"][0],
                    h5["robot/position"][0],
                    h5["robot/quaternion"][0],
                )
                command = np.broadcast_to(episode_command, (length, 6)).copy()

            if not np.isfinite(command).all():
                raise ValueError(f"Non-finite command in {path}")
            for name, expected in (("discontinuity", (length,)), ("terminated", (length,)),
                                   ("truncated", (length,))):
                if h5[name].shape != expected:
                    raise ValueError(f"Invalid {name} shape in {path}: {h5[name].shape}")
            reset_before = np.zeros(length, dtype=bool)
            if length:
                reset_before[0] = True
                terminated = np.asarray(h5["terminated"], dtype=bool)
                truncated = np.asarray(h5["truncated"], dtype=bool)
                # schema-3 physical resets already start a new episode.
                # Goal changes, relocations and pushes/falls are diagnostics,
                # not a privileged signal for clearing deployed GRU memory.
                reset_before[1:] |= terminated[:-1] | truncated[:-1]
            reset_indices = np.flatnonzero(reset_before)

            z_shape = h5["actions/z"].shape
            if z_shape not in {(length, _LATENT_DIM), (_LATENT_DIM,)}:
                raise ValueError(f"Invalid z shape in {path}: {z_shape}")

        label_path = None
        if self.label_root is not None:
            label_path = self.label_root / task / Path(relpath).name
            with h5py.File(label_path, "r") as labels:
                if int(labels.attrs.get("finalized", 0)) != 1:
                    raise ValueError(f"unfinalized reward-z label cache: {label_path}")
                if labels["z"].shape not in {(256,), (length, _LATENT_DIM)}:
                    raise ValueError(f"invalid reward z shape in {label_path}")
                if labels["raw_action"].shape != (length, _ACTION_DIM):
                    raise ValueError(f"invalid relabeled raw_action shape in {label_path}")
                if labels["actor_prompt"].shape != (length, _LATENT_DIM):
                    raise ValueError(f"invalid relabeled actor_prompt shape in {label_path}")
        return _Episode(path, relpath, task, Path(relpath).stem, length, label_path,
                        command, reset_indices)

    def _command(self, task: str) -> np.ndarray:
        command = np.zeros(6, dtype=np.float32)
        if self.commands_by_task is not None:
            command[_TASKS.index(task)] = 1.0
            command[3:] = self.commands_by_task[task]
        return command

    def _read_chunk(self, episode: _Episode, start: int, stop: int) -> dict[str, object]:
        with h5py.File(episode.path, "r") as h5:
            result: dict[str, object] = {
                "state": np.asarray(h5["state"][start:stop], dtype=np.float32),
                "last_action": np.asarray(h5["last_action"][start:stop], dtype=np.float32),
                "history_actor": np.asarray(h5["history_actor"][start:stop], dtype=np.float32),
                "depth": preprocess_depth(np.asarray(h5["depth_mm"][start:stop])),
                "discontinuity": np.asarray(h5["discontinuity"][start:stop], dtype=np.uint8),
                "discontinuity_kind": np.asarray(h5["discontinuity_kind"][start:stop], dtype=np.uint8),
                "terminated": np.asarray(h5["terminated"][start:stop], dtype=np.bool_),
                "truncated": np.asarray(h5["truncated"][start:stop], dtype=np.bool_),
            }
            if episode.label_path is None:
                z_shape = h5["actions/z"].shape
                if z_shape == (_LATENT_DIM,):
                    z = np.broadcast_to(np.asarray(h5["actions/z"], dtype=np.float32),
                                        (stop - start, _LATENT_DIM)).copy()
                else:
                    z = np.asarray(h5["actions/z"][start:stop], dtype=np.float32)
                if z.shape != (stop - start, _LATENT_DIM) or not np.isfinite(z).all():
                    raise ValueError(f"Invalid/non-finite z chunk in {episode.path} [{start}:{stop}]")
                result["z"] = z
                result["raw_action"] = np.asarray(h5["actions/raw_action"][start:stop], dtype=np.float32)
                result["actor_prompt"] = np.asarray(h5["actions/actor_prompt"][start:stop], dtype=np.float32)
            else:
                with h5py.File(episode.label_path, "r") as labels:
                    if labels["z"].shape == (_LATENT_DIM,):
                        z = np.broadcast_to(np.asarray(labels["z"], dtype=np.float32), (stop - start, _LATENT_DIM))
                    else:
                        z = np.asarray(labels["z"][start:stop], dtype=np.float32)
                    result["z"] = z.copy()
                    result["raw_action"] = np.asarray(labels["raw_action"][start:stop], dtype=np.float32)
                    result["actor_prompt"] = np.asarray(labels["actor_prompt"][start:stop], dtype=np.float32)
                if not np.isfinite(result["z"]).all():
                    raise ValueError(f"Non-finite reward z chunk in {episode.label_path} [{start}:{stop}]")
        result["command"] = episode.command[start:stop].copy()
        return result

    def iter_tbptt_batches(
        self,
        batch_size: int,
        chunk_length: int,
        *,
        shuffle_episodes: bool = False,
        seed: int = 0,
    ) -> Iterator[dict[str, object]]:
        """Yield ordered chunks; trainer handles hidden reset and detach."""
        if batch_size <= 0 or chunk_length <= 0:
            raise ValueError("batch_size and chunk_length must be positive")
        pending_paths = list(self.episode_paths)
        if shuffle_episodes and self.split == "train":
            np.random.default_rng(seed).shuffle(pending_paths)

        slots: list[_Episode | None] = [None] * batch_size
        next_episode = 0
        while True:
            new_episode = [False] * batch_size
            for lane, episode in enumerate(slots):
                if episode is not None and episode.cursor >= episode.length:
                    slots[lane] = None
                if slots[lane] is None and next_episode < len(pending_paths):
                    slots[lane] = self._make_episode(pending_paths[next_episode])
                    next_episode += 1
                    new_episode[lane] = True
            if all(episode is None for episode in slots):
                break

            valid_mask = torch.zeros((batch_size, chunk_length), dtype=torch.bool)
            reset_mask = torch.zeros_like(valid_mask)
            discontinuity = torch.zeros_like(valid_mask)
            discontinuity_kind = torch.zeros((batch_size, chunk_length), dtype=torch.uint8)
            terminated = torch.zeros_like(valid_mask)
            truncated = torch.zeros_like(valid_mask)
            step_index = torch.full((batch_size, chunk_length), -1, dtype=torch.long)
            observation = {
                "state": torch.zeros((batch_size, chunk_length, _STATE_DIM)),
                "last_action": torch.zeros((batch_size, chunk_length, _ACTION_DIM)),
                "history_actor": torch.zeros((batch_size, chunk_length, _HISTORY_DIM)),
                "depth": torch.zeros((batch_size, chunk_length, 1, 36, 64)),
            }
            z = torch.zeros((batch_size, chunk_length, _LATENT_DIM))
            command = torch.zeros((batch_size, chunk_length, 6))
            raw_action = torch.zeros((batch_size, chunk_length, _ACTION_DIM))
            actor_prompt = torch.zeros((batch_size, chunk_length, _LATENT_DIM))
            tasks: list[str | None] = [None] * batch_size
            episode_ids: list[str | None] = [None] * batch_size

            for lane, episode in enumerate(slots):
                if episode is None:
                    continue
                start = episode.cursor
                stop = min(start + chunk_length, episode.length)
                boundary_slot = int(np.searchsorted(episode.reset_indices, start, side="right"))
                if boundary_slot < len(episode.reset_indices):
                    stop = min(stop, int(episode.reset_indices[boundary_slot]))
                count = stop - start
                chunk = self._read_chunk(episode, start, stop)
                episode.cursor = stop
                tasks[lane], episode_ids[lane] = episode.task, episode.episode_id
                valid_mask[lane, :count] = True
                reset_slot = int(np.searchsorted(episode.reset_indices, start, side="left"))
                starts_at_reset = (
                    reset_slot < len(episode.reset_indices)
                    and int(episode.reset_indices[reset_slot]) == start
                )
                if new_episode[lane] or starts_at_reset:
                    reset_mask[lane, 0] = True
                discontinuity[lane, :count] = torch.as_tensor(chunk["discontinuity"] != 0)
                discontinuity_kind[lane, :count] = torch.as_tensor(chunk["discontinuity_kind"])
                terminated[lane, :count] = torch.as_tensor(chunk["terminated"])
                truncated[lane, :count] = torch.as_tensor(chunk["truncated"])
                step_index[lane, :count] = torch.arange(start, stop)
                for key in observation:
                    value = chunk[key]
                    observation[key][lane, :count] = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
                z[lane, :count] = torch.as_tensor(chunk["z"])
                command[lane, :count] = torch.as_tensor(chunk["command"])
                raw_action[lane, :count] = torch.as_tensor(chunk["raw_action"])
                actor_prompt[lane, :count] = torch.as_tensor(chunk["actor_prompt"])

            yield {
                "observation": observation,
                "z": z,
                "command": command,
                "raw_action": raw_action,
                "actor_prompt": actor_prompt,
                "valid_mask": valid_mask,
                "reset_mask": reset_mask,
                "discontinuity": discontinuity,
                "discontinuity_kind": discontinuity_kind,
                "terminated": terminated,
                "truncated": truncated,
                "step_index": step_index,
                "tasks": tasks,
                "episode_ids": episode_ids,
            }
