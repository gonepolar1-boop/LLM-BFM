from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _zbank_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with h5py.File(path, "r") as source:
        bank = source["z_bank"]
        if int(source.attrs["schema_version"]) != 1 or bank.ndim != 2 or bank.shape[1] != 256:
            raise ValueError(f"{path}: invalid z-bank schema or shape")
        if bank.dtype != "float32" or bank.shape[0] == 0:
            raise TypeError(f"{path}: invalid z-bank dtype or empty bank")
        digest.update(np.asarray(bank.shape, dtype="<i8").tobytes())
        for start in range(0, bank.shape[0], 2048):
            digest.update(np.asarray(bank[start : start + 2048], dtype="<f4").tobytes())
        recorded = str(source.attrs["zbank_sha256"])
    if digest.hexdigest() != recorded:
        raise ValueError(f"{path}: zbank_sha256 mismatch")
    return recorded


class StudentDataset(Dataset):
    """Read schema-3 episodes; privileged Teacher inputs and CF labels are opt-in."""

    def __init__(
        self,
        dataset_roots: str | Path | Sequence[str | Path] = (),
        *,
        episode_paths: Sequence[str | Path] = (),
        teacher_observation: bool = False,
        counterfactual_root: str | Path | None = None,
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

        self.teacher_observation = teacher_observation
        self.counterfactual_root = Path(counterfactual_root).resolve() if counterfactual_root else None
        self._source_hashes: dict[Path, str] = {}
        self._cf_manifest = None
        if self.counterfactual_root is not None:
            seen = {}
            for path in self.episode_paths:
                key = (path.parent.name, path.name)
                if key in seen and seen[key] != path:
                    raise ValueError(f"Conflicting episode roots for {key[0]}/{key[1]}")
                seen[key] = path
            with (self.counterfactual_root / "manifest.json").open(encoding="utf-8") as stream:
                manifest = json.load(stream)
            if int(manifest["sidecar_schema_version"]) != 1:
                raise ValueError("Unsupported counterfactual sidecar schema.")
            for field in ("teacher_checkpoint_sha256", "train_manifest_sha256", "zbank_sha256"):
                if len(str(manifest[field])) != 64:
                    raise ValueError(f"Invalid sidecar {field}.")
            if _zbank_sha256(self.counterfactual_root / "z_bank.h5") != manifest["zbank_sha256"]:
                raise ValueError("Counterfactual z-bank hash mismatch.")
            self._cf_manifest = manifest
            self._source_hashes = {path: _sha256(path) for path in self.episode_paths}

    def __len__(self) -> int:
        return len(self.episode_paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.episode_paths[index]
        with h5py.File(path, "r") as episode:
            if int(episode.attrs["schema_version"]) != 3 or int(episode.attrs["finalized"]) != 1:
                raise ValueError(f"{path}: expected finalized HDF5 schema 3")
            num_steps = int(episode.attrs["num_steps"])
            if num_steps <= 0:
                raise ValueError(f"{path}: episode has no frames")
            task = episode.attrs["task"]
            task = task.decode("utf-8") if isinstance(task, bytes) else str(task)
            if task != path.parent.name:
                raise ValueError(f"{path}: task attribute does not match its directory")

            data: dict[str, Any] = {}
            for key, (field, shape, dtype) in _FIELDS.items():
                dataset = episode[field]
                if dataset.shape != (num_steps, *shape) or dataset.dtype != dtype:
                    raise ValueError(f"{path}: invalid {field} shape or dtype")
                data[key] = _to_torch(dataset[:])

            if self.teacher_observation:
                for field, width in (
                    ("policy_state_context", 34),
                    ("privileged_self", 463),
                    ("policy_privileged_context", 34),
                ):
                    dataset = episode[field]
                    if dataset.shape != (num_steps, width) or dataset.dtype != "float32":
                        raise ValueError(f"{path}: invalid {field} shape or dtype")
                    data[field] = _to_torch(dataset[:])
                data["teacher_observation"] = {
                    "state": torch.cat((data["robot_state"], data["policy_state_context"]), -1),
                    "privileged_state": torch.cat(
                        (data["privileged_self"], data["policy_privileged_context"]), -1
                    ),
                    "last_action": data["last_action"],
                    "history_actor": data["history_actor"],
                }
                for field in ("policy_state_context", "privileged_self", "policy_privileged_context"):
                    del data[field]

            if self.counterfactual_root is not None:
                key = f"{task}/{path.name}"
                row = self._cf_manifest["episodes"][key]
                sidecar_path = self.counterfactual_root / task / path.name
                with h5py.File(sidecar_path, "r") as sidecar:
                    if int(sidecar.attrs["sidecar_schema_version"]) != 1 or int(sidecar.attrs["source_schema_version"]) != 3:
                        raise ValueError(f"{sidecar_path}: invalid sidecar schema")
                    if int(sidecar.attrs["num_steps"]) != num_steps or int(row["num_steps"]) != num_steps:
                        raise ValueError(f"{sidecar_path}: source frame count mismatch")
                    if sidecar.attrs["source_task"] != task or sidecar.attrs["source_episode"] != path.name:
                        raise ValueError(f"{sidecar_path}: source episode mismatch")
                    if path not in self._source_hashes:
                        self._source_hashes[path] = _sha256(path)
                    source_hash = self._source_hashes[path]
                    if source_hash != row["source_sha256"] or source_hash != sidecar.attrs["source_sha256"]:
                        raise ValueError(f"{sidecar_path}: source SHA256 mismatch")
                    for field in ("teacher_checkpoint_sha256", "train_manifest_sha256", "zbank_sha256"):
                        if sidecar.attrs[field] != self._cf_manifest[field]:
                            raise ValueError(f"{sidecar_path}: {field} mismatch")
                    if int(sidecar.attrs["seed"]) != int(self._cf_manifest["seed"]):
                        raise ValueError(f"{sidecar_path}: seed mismatch")
                    k = int(self._cf_manifest["k"])
                    for field, shape in (
                        ("counterfactual_z", (num_steps, k, 256)),
                        ("counterfactual_action", (num_steps, k, 29)),
                    ):
                        dataset = sidecar[field]
                        if dataset.shape != shape or dataset.dtype != "float32" or dataset.compression != "lzf":
                            raise ValueError(f"{sidecar_path}: invalid {field} shape, dtype, or compression")
                        data[field] = _to_torch(dataset[:])

        data["episode_index"] = index
        data["depth"] = preprocess_depth(data["depth"].float().unsqueeze(1) / 1000.0)
        return data
