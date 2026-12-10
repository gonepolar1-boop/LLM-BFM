#!/usr/bin/env python3
"""Replay Teacher labels and optionally write counterfactual sidecars."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

IBFM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(IBFM_ROOT))
from humanoidverse.agents.student_distillation import FrozenTeacher, checkpoint_sha256


K = 4
SEED = 4728
TOLERANCE = 1e-5
NEAR_DUPLICATE_L2 = 1e-3
_FIELDS = {
    "state": ("state", 64),
    "state_context": ("policy_state_context", 34),
    "privileged_self": ("privileged_self", 463),
    "privileged_context": ("policy_privileged_context", 34),
    "last_action": ("last_action", 29),
    "history_actor": ("history_actor", 372),
    "z": ("actions/z", 256),
    "raw_action": ("actions/raw_action", 29),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array, dtype="<f4")
    digest = hashlib.sha256(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _paths(values: list[str]) -> list[Path]:
    unique = {}
    for value in values:
        path = Path(value).resolve(strict=True)
        if not path.is_file():
            raise FileNotFoundError(path)
        key = (path.parent.name, path.name)
        if key in unique and unique[key] != path:
            raise ValueError(f"Conflicting sources for {key[0]}/{key[1]}")
        unique[key] = path
    if not unique:
        raise ValueError("At least one explicit episode path is required.")
    return [unique[key] for key in sorted(unique)]


def _task(episode: h5py.File, path: Path) -> str:
    value = episode.attrs["task"]
    value = value.decode("utf-8") if isinstance(value, bytes) else str(value)
    if value != path.parent.name:
        raise ValueError(f"{path}: task attribute does not match its directory")
    return value


def _read_teacher_arrays(path: Path) -> dict[str, np.ndarray]:
    arrays = {}
    with h5py.File(path, "r") as episode:
        if int(episode.attrs["schema_version"]) != 3 or int(episode.attrs["finalized"]) != 1:
            raise ValueError(f"{path}: expected finalized HDF5 schema 3")
        steps = int(episode.attrs["num_steps"])
        if steps <= 0:
            raise ValueError(f"{path}: episode has no frames")
        _task(episode, path)
        for key, (field, width) in _FIELDS.items():
            dataset = episode[field]
            if dataset.shape != (steps, width) or dataset.dtype != "float32":
                raise ValueError(f"{path}: invalid {field} shape or dtype")
            arrays[key] = dataset[:]
    return arrays


def _obs(arrays: dict[str, np.ndarray], start: int, end: int) -> dict[str, torch.Tensor]:
    return {
        "state": torch.from_numpy(
            np.concatenate((arrays["state"][start:end], arrays["state_context"][start:end]), -1).copy()
        ),
        "privileged_state": torch.from_numpy(
            np.concatenate(
                (arrays["privileged_self"][start:end], arrays["privileged_context"][start:end]), -1
            ).copy()
        ),
        "last_action": torch.from_numpy(arrays["last_action"][start:end].copy()),
        "history_actor": torch.from_numpy(arrays["history_actor"][start:end].copy()),
    }


def _replay_error(teacher: FrozenTeacher, arrays: dict[str, np.ndarray], batch_size: int) -> float:
    error = 0.0
    for start in range(0, len(arrays["z"]), batch_size):
        end = min(start + batch_size, len(arrays["z"]))
        action = teacher.action(_obs(arrays, start, end), torch.from_numpy(arrays["z"][start:end]))
        action = action.float().cpu().numpy()
        target = arrays["raw_action"][start:end]
        if not np.isfinite(action).all() or not np.isfinite(target).all():
            return float("inf")
        error = max(error, float(np.max(np.abs(action - target))))
    return error


def _verify_replay(
    teacher: FrozenTeacher, paths: list[Path], tolerance: float, batch_size: int, hash_sources: bool
) -> dict[Path, dict]:
    results = {}
    for path in paths:
        source_hash = _sha256(path) if hash_sources else None
        arrays = _read_teacher_arrays(path)
        error = _replay_error(teacher, arrays, batch_size)
        if error > tolerance:
            raise ValueError(
                f"{path}: raw_action replay error {error:.9g} exceeds tolerance {tolerance:.9g}; "
                "no counterfactual sidecars were written."
            )
        results[path] = {
            "source_sha256": source_hash,
            "num_steps": len(arrays["z"]),
            "task": path.parent.name,
            "max_replay_error": error,
        }
        print(f"replay_ok {path} max_abs_error={error:.9g}", flush=True)
    return results


def _make_z_bank(paths: list[Path], known_hashes: dict[Path, str], k: int):
    rows, manifest = [], []
    for path in paths:
        with h5py.File(path, "r") as episode:
            if int(episode.attrs["schema_version"]) != 3 or int(episode.attrs["finalized"]) != 1:
                raise ValueError(f"{path}: expected finalized schema-3 training episode")
            task = _task(episode, path)
            steps = int(episode.attrs["num_steps"])
            dataset = episode["actions/z"]
            if dataset.shape != (steps, 256) or dataset.dtype != "float32":
                raise ValueError(f"{path}: invalid actions/z shape or dtype")
            z = dataset[:]
        if not np.isfinite(z).all():
            raise ValueError(f"{path}: actions/z contains non-finite values")
        rows.append(z)
        manifest.append({
            "episode": f"{task}/{path.name}",
            "source_sha256": known_hashes.get(path) or _sha256(path),
        })
    bank = np.ascontiguousarray(np.unique(np.concatenate(rows), axis=0), dtype=np.float32)
    if len(bank) < k + 1:
        raise ValueError(f"Training episodes provide only {len(bank)} unique z values; need at least {k + 1}.")
    manifest.sort(key=lambda row: row["episode"])
    return bank, manifest


def _choose_z(rng, bank: np.ndarray, current: np.ndarray, threshold: float, k: int) -> np.ndarray:
    selected, seen = [], set()
    attempts = 0
    while len(selected) < k and attempts < 1024:
        index = int(rng.integers(len(bank)))
        attempts += 1
        if index not in seen and np.linalg.norm(bank[index] - current) > threshold:
            selected.append(index)
            seen.add(index)
    if len(selected) < k:
        for index in rng.permutation(len(bank)):
            index = int(index)
            if index not in seen and np.linalg.norm(bank[index] - current) > threshold:
                selected.append(index)
                seen.add(index)
                if len(selected) == k:
                    break
    if len(selected) != k:
        raise ValueError(f"Fewer than {k} z values have L2 distance > {threshold} from current z.")
    return np.asarray(selected)


def _write_bank(path: Path, bank: np.ndarray, bank_hash: str) -> None:
    with h5py.File(path, "x") as output:
        output.attrs["schema_version"] = 1
        output.attrs["zbank_sha256"] = bank_hash
        output.create_dataset(
            "z_bank", data=bank, dtype="float32", chunks=(min(2048, len(bank)), 256), compression="lzf"
        )


def _write_sidecar(
    output_path: Path,
    source_path: Path,
    meta: dict,
    arrays: dict[str, np.ndarray],
    bank: np.ndarray,
    rng: np.random.Generator,
    teacher: FrozenTeacher,
    teacher_hash: str,
    train_hash: str,
    bank_hash: str,
    seed: int,
    tolerance: float,
    near_l2: float,
    batch_size: int,
    k: int,
) -> None:
    steps = len(arrays["z"])
    indices = np.stack([_choose_z(rng, bank, z, near_l2, k) for z in arrays["z"]])
    labels_z = bank[indices]
    chunk_steps = max(1, min(128, batch_size // k))
    with h5py.File(output_path, "x") as output:
        for key, value in {
            "sidecar_schema_version": 1,
            "source_schema_version": 3,
            "source_task": meta["task"],
            "source_episode": source_path.name,
            "num_steps": steps,
            "source_sha256": meta["source_sha256"],
            "teacher_checkpoint_sha256": teacher_hash,
            "train_manifest_sha256": train_hash,
            "zbank_sha256": bank_hash,
            "seed": seed,
            "k": k,
            "z_near_duplicate_l2": near_l2,
            "replay_tolerance": tolerance,
            "raw_action_replay_max_abs_error": meta["max_replay_error"],
        }.items():
            output.attrs[key] = value
        for field, width in (("counterfactual_z", 256), ("counterfactual_action", 29)):
            output.create_dataset(
                field,
                shape=(steps, k, width),
                dtype="float32",
                chunks=(min(chunk_steps, steps), k, width),
                compression="lzf",
            )
        for start in range(0, steps, chunk_steps):
            end = min(start + chunk_steps, steps)
            obs = _obs(arrays, start, end)
            count = end - start
            repeated = {
                key: value[:, None, :].expand(count, k, value.shape[-1]).reshape(count * k, -1)
                for key, value in obs.items()
            }
            z = torch.from_numpy(labels_z[start:end].reshape(count * k, 256).copy())
            action = teacher.action(repeated, z).float().cpu().numpy().reshape(count, k, 29)
            output["counterfactual_z"][start:end] = labels_z[start:end]
            output["counterfactual_action"][start:end] = action


def _cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("replay", "generate"):
        command = commands.add_parser(name)
        command.add_argument("--checkpoint-dir", required=True)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        command.add_argument("--batch-size", type=int, default=512)
        command.add_argument("--tolerance", type=float, default=TOLERANCE)
        command.add_argument("--episode-paths", nargs="+", required=True)
    generate = commands.choices["generate"]
    generate.add_argument("--train-episode-paths", nargs="+", required=True)
    generate.add_argument("--replay-batch-size", type=int, default=512)
    generate.add_argument("--counterfactual-root", required=True)
    generate.add_argument("--seed", type=int, default=SEED)
    generate.add_argument("--near-duplicate-l2", type=float, default=NEAR_DUPLICATE_L2)
    generate.add_argument("--counterfactual-k", type=int, default=K)
    return parser.parse_args()


def main() -> None:
    args = _cli()
    if args.batch_size <= 0 or not np.isfinite(args.tolerance) or args.tolerance < 0:
        raise ValueError("batch size must be positive and tolerance finite and nonnegative")
    if args.command == "generate" and (
        not np.isfinite(args.near_duplicate_l2) or args.near_duplicate_l2 < 0
    ):
        raise ValueError("near-duplicate L2 threshold must be finite and nonnegative")

    episode_paths = _paths(args.episode_paths)
    teacher = FrozenTeacher.from_checkpoint(args.checkpoint_dir, device=args.device)
    if args.command == "replay":
        _verify_replay(teacher, episode_paths, args.tolerance, args.batch_size, False)
        print(f"replay_verified episodes={len(episode_paths)} tolerance={args.tolerance:.9g}")
        return

    train_paths = _paths(args.train_episode_paths)
    if args.counterfactual_k <= 0:
        raise ValueError("--counterfactual-k must be positive")
    if not set(episode_paths).issubset(train_paths):
        raise ValueError("generate --episode-paths must be a subset of explicit --train-episode-paths")
    replay = _verify_replay(teacher, episode_paths, args.tolerance, args.replay_batch_size, True)
    bank, train_rows = _make_z_bank(train_paths, {p: v["source_sha256"] for p, v in replay.items()}, args.counterfactual_k)
    train_payload = {row["episode"]: row["source_sha256"] for row in train_rows}
    train_hash = hashlib.sha256(
        json.dumps(train_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    bank_hash = _array_sha256(bank)
    teacher_hash = checkpoint_sha256(args.checkpoint_dir)

    root = Path(args.counterfactual_root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    _write_bank(root / "z_bank.h5", bank, bank_hash)
    rng = np.random.default_rng(args.seed)
    for source in episode_paths:
        arrays = _read_teacher_arrays(source)
        target = root / source.parent.name / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_sidecar(
            target, source, replay[source], arrays, bank, rng, teacher, teacher_hash, train_hash,
            bank_hash, args.seed, args.tolerance, args.near_duplicate_l2, args.batch_size, args.counterfactual_k,
        )

    manifest = {
        "sidecar_schema_version": 1,
        "source_schema_version": 3,
        "raw_replay_batch_size": args.replay_batch_size,
        "counterfactual_query_batch_size": args.batch_size,
        "teacher_checkpoint_sha256": teacher_hash,
        "train_manifest_sha256": train_hash,
        "train_episode_manifest": train_rows,
        "zbank_sha256": bank_hash,
        "seed": args.seed,
        "k": args.counterfactual_k,
        "episodes": {
            f"{meta['task']}/{path.name}": {
                "source_sha256": meta["source_sha256"],
                "num_steps": meta["num_steps"],
            }
            for path, meta in replay.items()
        },
    }
    with (root / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"counterfactuals_written episodes={len(episode_paths)} k={args.counterfactual_k} seed={args.seed} root={root}")


if __name__ == "__main__":
    main()
