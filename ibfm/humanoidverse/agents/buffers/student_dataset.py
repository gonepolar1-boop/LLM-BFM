"""Read complete schema-3 Teacher episodes for direct-z Student distillation."""

from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from ...utils.helpers import D435I_CONFIG, preprocess_depth


class StudentDataset(Dataset):
    """One item is one time-ordered episode, with tensors on CPU.

    Pass task-parent dataset roots or an explicit episode path list. Duplicate
    resolved paths are read once. All finalized episodes, including failures,
    are retained. The Trainer manages batching, chunks and GRU hidden state;
    an episode's time axis must not be treated as independent batch elements.
    """

    def __init__(
        self,
        dataset_roots: str | Path | Sequence[str | Path] | None = None,
        *,
        episode_paths: Sequence[str | Path] | None = None,
    ) -> None:
        if (dataset_roots is None) == (episode_paths is None):
            raise ValueError("Provide dataset_roots or episode_paths, not both.")
        if episode_paths is None:
            roots = [dataset_roots] if isinstance(dataset_roots, (str, Path)) else dataset_roots
            episode_paths = []
            for root in roots:
                root = Path(root).resolve(strict=True)
                if not root.is_dir():
                    raise NotADirectoryError(root)
                episode_paths.extend(sorted(root.glob("*/episode_*.h5")))
        self.episode_paths = tuple(sorted({Path(path).resolve(strict=True) for path in episode_paths}))
        if not self.episode_paths:
            raise ValueError("No episode_*.h5 files found in the supplied datasets.")

    def __len__(self) -> int:
        return len(self.episode_paths)

    def __getitem__(self, index: int) -> dict:
        path = self.episode_paths[index]
        with h5py.File(path, "r") as episode:
            if int(episode.attrs["schema_version"]) != 3 or int(episode.attrs["finalized"]) != 1:
                raise ValueError(f"{path}: expected a finalized schema-3 episode.")
            steps = int(episode.attrs["num_steps"])
            if steps <= 0:
                raise ValueError(f"{path}: episode is empty.")
            shapes = {
                "depth_mm": (D435I_CONFIG.height, D435I_CONFIG.width),
                "state": (64,),
                "last_action": (29,),
                "history_actor": (372,),
                "actions/z": (256,),
                "actions/raw_action": (29,),
                "actions/current_action": (29,),
                "terminated": (),
                "truncated": (),
                "discontinuity": (),
                "discontinuity_kind": (),
            }
            for name, tail in shapes.items():
                if episode[name].shape != (steps, *tail):
                    raise ValueError(f"{path}: {name} must have shape {(steps, *tail)}.")

            # Preserve saturated 65535 as 65.535m until after interpolation.
            depth_m = torch.from_numpy(episode["depth_mm"][:].astype(np.float32)) / 1000.0
            observation = {
                "state": torch.from_numpy(episode["state"][:]),
                "last_action": torch.from_numpy(episode["last_action"][:]),
                "history_actor": torch.from_numpy(episode["history_actor"][:]),
                "depth": preprocess_depth(depth_m.unsqueeze(1)),  # [T,1,36,64]
            }
            return {
                "observation": observation,
                "z": torch.from_numpy(episode["actions/z"][:]),
                "raw_action": torch.from_numpy(episode["actions/raw_action"][:]),
                "current_action": torch.from_numpy(episode["actions/current_action"][:]),
                "terminated": torch.from_numpy(episode["terminated"][:]).bool(),
                "truncated": torch.from_numpy(episode["truncated"][:]).bool(),
                "discontinuity": torch.from_numpy(episode["discontinuity"][:]).bool(),
                "discontinuity_kind": torch.from_numpy(episode["discontinuity_kind"][:]),
            }
