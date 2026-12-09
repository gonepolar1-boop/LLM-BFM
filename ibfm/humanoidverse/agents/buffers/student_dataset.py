from collections.abc import Sequence
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset

from ...utils.helpers import D435I_CONFIG, preprocess_depth
from .transition import _to_torch


_FIELDS = {
    "depth": ("depth_mm", (D435I_CONFIG.height, D435I_CONFIG.width), "uint16"),
    "robot_state": ("state", (64,), "float32"),
    "last_action": ("last_action", (29,), "float32"),
    "history_actor": ("history_actor", (372,), "float32"),
    "z": ("actions/z", (256,), "float32"),
    "raw_action": ("actions/raw_action", (29,), "float32"),
    "current_action": ("actions/current_action", (29,), "float32"),
    "terminated": ("terminated", (), "uint8"),
    "truncated": ("truncated", (), "uint8"),
    "discontinuity": ("discontinuity", (), "uint8"),
    "discontinuity_kind": ("discontinuity_kind", (), "uint8"),
}


class StudentDataset(Dataset):
    """Read complete schema-3 episodes without splitting or filtering failures.

    Each dataset root contains task/episode_*.h5 files. Explicit episode_paths
    may also be supplied. Paths are deduplicated after resolving symlinks.
    Items have variable lengths; batching and recurrent state belong to the trainer.
    """

    def __init__(
        self,
        dataset_roots: str | Path | Sequence[str | Path] = (),
        *,
        episode_paths: Sequence[str | Path] = (),
    ) -> None:
        if isinstance(dataset_roots, (str, Path)):
            dataset_roots = (dataset_roots,)
        paths = [Path(path) for path in episode_paths]
        for root in dataset_roots:
            root = Path(root)
            if not root.is_dir():
                raise NotADirectoryError(root)
            episodes = sorted(root.glob("*/episode_*.h5"))
            if not episodes:
                raise ValueError(f"No task/episode_*.h5 files found in {root}")
            paths.extend(episodes)
        self.episode_paths = sorted({path.resolve(strict=True) for path in paths})
        if not self.episode_paths:
            raise ValueError("Provide dataset roots or episode paths.")

    def __len__(self) -> int:
        return len(self.episode_paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path = self.episode_paths[index]
        with h5py.File(path, "r") as episode:
            if int(episode.attrs["schema_version"]) != 3:
                raise ValueError(f"{path}: expected HDF5 schema 3")
            if int(episode.attrs["finalized"]) != 1:
                raise ValueError(f"{path}: episode is not finalized")
            num_steps = int(episode.attrs["num_steps"])
            if num_steps <= 0:
                raise ValueError(f"{path}: episode has no frames")

            data = {}
            for key, (field, shape, dtype) in _FIELDS.items():
                dataset = episode[field]
                expected_shape = (num_steps, *shape)
                if dataset.shape != expected_shape:
                    raise ValueError(f"{path}: {field} shape {dataset.shape}, expected {expected_shape}")
                if dataset.dtype != dtype:
                    raise TypeError(f"{path}: {field} dtype {dataset.dtype}, expected {dtype}")
                data[key] = _to_torch(dataset[:])

        # Preserve saturated 65535 as 65.535 m until interpolation. The shared
        # function replaces invalid 0, resizes, clips, then normalizes.
        depth_m = data["depth"].float().unsqueeze(1) / 1000.0  # [T,1,72,128]
        data["depth"] = preprocess_depth(depth_m)  # [T,1,36,64]
        return data
