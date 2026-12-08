"""Per-frame latent providers for fixed, recorded, and controller-selected z.

The oracle path loads the same task launcher wrappers used by sim2sim and calls
their original controller ``latent`` and ``update`` methods.  The nonprivileged
path accepts a selector callback that receives only legal Student observations
and the policy command.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Mapping

import h5py
import numpy as np
import torch


IBFM = Path(__file__).resolve().parents[1]
REPO = IBFM.parent
ASSET_ROOT = Path(os.environ.get("IBFM_ASSET_ROOT", str(IBFM))).expanduser()
Z_DIM = 256
PROVIDER_MODES = (
    "teacher_oracle_dynamic",
    "recorded_dynamic",
    "fixed_reward_z",
    "nonprivileged_dynamic",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _relocate_path(value: str | Path | None) -> Path | None:
    if value is None or str(value) == "":
        return None
    raw = str(value).replace("\\", "/")
    path = Path(raw).expanduser()
    if path.exists():
        return path.resolve()
    parts = [part for part in raw.split("/") if part and part != "."]
    if "ibfm" in parts:
        candidate = ASSET_ROOT.joinpath(*parts[parts.index("ibfm") + 1 :])
        if candidate.exists():
            return candidate.resolve()
    if "tasks" in parts:
        candidate = ASSET_ROOT.joinpath(*parts[parts.index("tasks") :])
        if candidate.exists():
            return candidate.resolve()
    if not path.is_absolute():
        candidate = REPO / path
        if candidate.exists():
            return candidate.resolve()
    return path


def _reject_lfs_pointer(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        first = stream.readline(160)
    if first.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise RuntimeError(
            f"{path} is a Git LFS pointer, not the latent asset. Set IBFM_ASSET_ROOT "
            "to the checkout containing the real task assets."
        )


def _as_z(value: Any, *, device: torch.device, name: str, allow_sequence: bool = False) -> torch.Tensor:
    result = torch.as_tensor(value, dtype=torch.float32, device=device)
    if result.ndim == 1:
        result = result.unsqueeze(0)
    if result.ndim != 2 or result.shape[-1] != Z_DIM:
        raise ValueError(f"{name} must have shape [1, {Z_DIM}] or [T, {Z_DIM}], got {tuple(result.shape)}")
    if not allow_sequence and result.shape[0] != 1:
        raise ValueError(f"{name} must contain one z, got {tuple(result.shape)}")
    if result.shape[0] == 0 or not torch.isfinite(result).all():
        raise ValueError(f"{name} must be non-empty and finite")
    return result


def _file_hash_if_present(path: Any) -> str | None:
    resolved = _relocate_path(path) if path is not None else None
    if resolved is None or not resolved.is_file():
        return None
    return _sha256(resolved)


def _latent_fingerprints(value: Any, prefix: str = "z") -> dict[str, str]:
    result: dict[str, str] = {}
    if isinstance(value, Mapping):
        for key, item in value.items():
            result.update(_latent_fingerprints(item, f"{prefix}.{key}"))
    else:
        tensor = torch.as_tensor(value).detach().cpu().contiguous()
        result[prefix] = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    return result


@contextlib.contextmanager
def _temporary_environment(values: Mapping[str, str]):
    previous = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            os.environ[key] = str(value)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def load_task_runtime_environment(
    task: str,
    scene: Mapping[str, Any] | None = None,
    initial: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Resolve wrapper environment values, with recorded scene values taking priority."""

    task = task.lower().replace("-", "_")
    if task not in {"push_box", "carry_box", "kick_box"}:
        raise ValueError(f"Unsupported task {task!r}")
    task_dir = ASSET_ROOT / "tasks" / task
    if task == "push_box":
        defaults = {
            "UFO_PUSH_V2_START_WITH_REPOSITION": "1",
            "UFO_PUSH_V2_HOLD_DRIVE": "1",
            "UFO_PUSH_V2_REACQUIRE_BLEND_MAX": "0.0",
            "UFO_PUSH_V2_STALL_PULSE_BLEND_MAX": "0.0",
            "UFO_PUSH_V2_STALL_PULSE_DELAY_SECONDS": "0.50",
            "UFO_PUSH_V2_STALL_PULSE_RAMP_SECONDS": "0.50",
            "UFO_PUSH_V2_ACQUIRE_DRIVE_BLEND_SECONDS": "0.40",
            "UFO_PUSH_TIMED_ACQUIRE_CROUCH_SECONDS": "0.65",
            "UFO_PUSH_TIMED_ACQUIRE_SETTLE_SECONDS": "0.25",
            "UFO_PUSH_TIMED_ACQUIRE_SETTLE_LATENT_DIR": str(task_dir / "latents/selected/acquire_hand_layout_v2"),
            "UFO_PUSH_V2_HANDPUSH_HOLD_LATENT_DIR": str(task_dir / "latents/selected/drive_handpush_hold_v1"),
            "UFO_PUSH_V2_HANDPUSH_HOLD_BLEND_BASE": "0.0",
            "UFO_PUSH_V2_HANDPUSH_HOLD_BLEND_MAX": "0.30",
            "UFO_PUSH_V2_HANDPUSH_HOLD_HEIGHT_ENTER": "0.65",
            "UFO_PUSH_V2_HANDPUSH_HOLD_HEIGHT_EXIT": "0.58",
            "UFO_PUSH_V2_HANDPUSH_HOLD_RISE_SECONDS": "0.50",
            "UFO_PUSH_V2_HANDPUSH_HOLD_FALL_SECONDS": "0.50",
            "UFO_PUSH_V2_HANDPUSH_HOLD_ON_CONTACT_LOSS": "0",
            "UFO_PUSH_V2_FORCE_DRIVE_CONTACT_OBS": "1",
        }
    elif task == "kick_box":
        defaults = {
            "UFO_KICK_START_WITH_REPOSITION": "1",
            "UFO_PUSH_V2_HOLD_DRIVE": "1",
            "UFO_PUSH_V2_REACQUIRE_BLEND_MAX": "0.0",
            "UFO_PUSH_V2_STALL_PULSE_BLEND_MAX": "0.0",
            "UFO_KICK_NOHAND_REKICK_GUARD": "0",
            "UFO_KICK_REKICK_LATENT_PATH": "",
            "UFO_KICK_REKICK_LATENT_WEIGHT": "0.5",
            "UFO_KICK_HEIGHT_GUARD_ARM_WEIGHT": "1.00",
            "UFO_KICK_HEIGHT_GUARD_WAIST_WEIGHT": "0.65",
            "UFO_KICK_HEIGHT_GUARD_LEG_WEIGHT": "0.35",
            "UFO_KICK_HEIGHT_GUARD_ENTER_M": "0.75",
            "UFO_KICK_HEIGHT_GUARD_EXIT_M": "0.80",
            "UFO_KICK_HEIGHT_GUARD_DWELL_STEPS": "1",
            "UFO_KICK_HEIGHT_GUARD_RAMP_S": "0.12",
            "UFO_KICK_HEIGHT_GUARD_MAX_ACTIVE_S": "0.6",
            "UFO_KICK_HEIGHT_GUARD_COOLDOWN_S": "0.8",
        }
    else:
        defaults = {
            "UFO_Z3D_RANDOM_HEIGHT_RESET": "1",
            "UFO_Z3D_XY_ALIGN_DISTANCE_OVERRIDE": "0.20",
            "UFO_Z3D_XY_ALIGN_DISTANCE": "0.20",
            "UFO_Z3D_XY_ALIGN_EXIT_DISTANCE_OVERRIDE": "0.22",
            "UFO_Z3D_XY_ALIGN_EXIT_DISTANCE": "0.22",
            "UFO_Z3D_PLACE_ENTRY_DISTANCE": "0.22",
            "UFO_Z3D_PLACE_ENTRY_SPEED_OVERRIDE": "0.50",
            "UFO_Z3D_PLACE_ENTRY_SPEED": "0.50",
            "UFO_Z3D_TERMINAL_RADIUS": "0.195",
            "UFO_Z3D_TERMINAL_EXIT_RADIUS": "0.20",
            "UFO_Z3D_TERMINAL_SPEED": "0.15",
            "UFO_Z3D_TERMINAL_STEPS": "10",
            "UFO_Z3D_TERMINAL_EXIT_STEPS": "1",
            "UFO_Z3D_MAX_LIFT_SWITCH_HEIGHT": "0.78",
            "UFO_Z3D_LIFT_HYSTERESIS_BAND": "0.50",
            "UFO_Z3D_TRANSPORT_FIXED_BAND": "original",
            "UFO_PIVOT_ARRIVAL_SPEED": "0.15",
            "UFO_PIVOT_RESPONSE_SECONDS": "0.50",
            "UFO_PIVOT_MAX_SECONDS": "5.0",
            "UFO_PIVOT_COOLDOWN_SECONDS": "0.50",
            "UFO_PIVOT_STALL_WINDOW_SECONDS": "0.50",
            "UFO_PIVOT_MIN_RECENT_YAW_RAD": "0.03",
            "UFO_PIVOT_MIN_BEARING_IMPROVEMENT_DEG": "3.0",
            "UFO_PIVOT_MAX_HEIGHT_DRIFT_M": "0.08",
            "UFO_PIVOT_MIN_BOX_UPRIGHT": "0.85",
        }

    # Honor explicit environment from the active launcher, then restore values
    # persisted into a newer episode's scene metadata.
    values = dict(defaults)
    for key, value in os.environ.items():
        if key.startswith("UFO_"):
            values[key] = value
    scene = scene or {}
    for name in ("sampling_environment", "launcher_environment", "wrapper_environment", "controller_environment"):
        recorded = scene.get(name)
        if isinstance(recorded, Mapping):
            for key, value in recorded.items():
                if value is not None:
                    values[str(key)] = str(value)
    if task == "carry_box":
        initial = initial or {}
        object_position = initial.get("initial_box_position")
        goal_position = initial.get("goal_position")
        initial_z = (object_position[2] if object_position is not None and len(object_position) >= 3
                     else scene.get("initial_box_center_height"))
        target_z = None
        sampling = scene.get("sampling_environment", {})
        if isinstance(sampling, Mapping):
            target_z = sampling.get("TARGET_HEIGHT")
        if target_z is None and goal_position is not None and len(goal_position) >= 3:
            target_z = goal_position[2]
        if initial_z is not None:
            values["UFO_Z3D_INITIAL_BOX_Z"] = str(initial_z)
        if target_z is not None:
            values["UFO_Z3D_TARGET_BOX_Z"] = str(target_z)
    for key, value in tuple(values.items()):
        if not value or not (key.endswith("_LATENT_DIR") or key.endswith("_LATENT_PATH")):
            continue
        resolved = _relocate_path(value)
        if resolved is not None and resolved.exists():
            values[key] = str(resolved)
    return values


def _import_file(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load task controller file: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_task_controller_runtime(task: str) -> tuple[ModuleType, type, Path]:
    from student.teacher_query import _activate_overlay

    task = task.lower().replace("-", "_")
    _activate_overlay(task)
    if task == "push_box":
        launcher_path = IBFM / "tasks/push_box/two_stage_timed_acquire_sim2sim.py"
        launcher = _import_file("_ibfm_z_provider_push_two_stage", launcher_path)
        runtime = launcher.runtime
        return runtime, runtime.DirectPushController, launcher_path
    if task == "carry_box":
        launcher_path = IBFM / "tasks/carry_box/z_aware_height_banded_sim2sim.py"
        launcher = _import_file("_ibfm_z_provider_carry_zaware", launcher_path)
        rolling_guard = launcher._load_rolling_guard()
        closed_loop = rolling_guard._load_pivot_v1()
        near_align = closed_loop.pivot_v1._load_near_align_v1()
        near_align._install_initialise_state_compatibility()
        runtime = near_align._load_frozen_controller()
        near_align._install_near_align_controller(runtime)
        closed_loop._install_metric_probe(runtime)
        closed_loop._install_closed_loop_controller(runtime)
        rolling_guard._install_rolling_guard(runtime)
        launcher._install_height_banded_controller(runtime)
        return runtime, runtime.PhaseController, launcher_path
    if task == "kick_box":
        launcher_path = IBFM / "tasks/kick_box/kick_box_sim2sim.py"
        launcher = _import_file("_ibfm_z_provider_kick_controller", launcher_path)
        runtime = launcher.module
        return runtime, runtime.DirectPushController, launcher_path
    raise ValueError(f"Unsupported task {task!r}")


def _parse_task_defaults(runtime: ModuleType) -> argparse.Namespace:
    """Ask the official parser for its defaults without consuming rollout CLI flags."""

    original = argparse.ArgumentParser.parse_args

    def parse_defaults(parser, args=None, namespace=None):
        return parser.parse_known_args([], namespace=namespace)[0]

    argparse.ArgumentParser.parse_args = parse_defaults
    try:
        return runtime.parse_args()
    finally:
        argparse.ArgumentParser.parse_args = original


_PATH_ARGS = {
    "model_folder", "latent_dir", "motion_cache", "robot_config", "box_config",
    "get_up_latent", "get_up_stand_latent", "trace_csv", "summary_path", "output_path",
    "direct_push_turn_latent_dir", "direct_push_align_pivot_latent_dir",
    "direct_push_stop_latent_dir", "direct_push_backoff_latent_dir",
    "direct_push_recovery_latent_dir", "direct_push_contact_acquire_latent_dir",
    "direct_place_turn_latent_dir", "direct_place_terminal_latent_dir",
}


def load_task_controller_args(
    task: str,
    scene: Mapping[str, Any] | None = None,
    *,
    runtime: ModuleType | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> argparse.Namespace:
    """Build official controller arguments from recorded ``vars(args)`` plus parser defaults."""

    if runtime is None:
        runtime, _controller, _path = _load_task_controller_runtime(task)
    scene = scene or {}
    # schema-3 stores the original complete vars(args), including defaults.
    # Do not call a required-argument parser with an empty command line.
    values = {} if scene else vars(_parse_task_defaults(runtime)).copy()
    values.update({key: value for key, value in scene.items() if key not in {
        "sampling_environment", "launcher_environment", "wrapper_environment", "controller_environment"
    }})
    values.update(dict(overrides or {}))
    for key in _PATH_ARGS:
        value = values.get(key)
        if isinstance(value, (str, Path)) and value:
            values[key] = _relocate_path(value)
    args = argparse.Namespace(**values)
    if not hasattr(args, "controller_mode"):
        args.controller_mode = "carry" if task == "carry_box" else "push-direct"
    latent_dir = getattr(args, "latent_dir", None)
    if latent_dir is None:
        task_dir = ASSET_ROOT / "tasks" / task
        fallback = {
            "push_box": task_dir / "latents/selected/drive",
            "carry_box": task_dir / "latents",
            "kick_box": task_dir / "latents/candidates/kick25_min75",
        }[task]
        args.latent_dir = fallback
    return args


def _load_get_up(runtime: ModuleType, path: Any, device: torch.device) -> torch.Tensor:
    resolved = _relocate_path(path)
    if resolved is None:
        raise ValueError("The recorded task scene must provide --get-up-latent for dynamic oracle z")
    _reject_lfs_pointer(resolved)
    return _as_z(runtime._load_get_up_latent(resolved, device), device=device, name="get_up", allow_sequence=True)


def load_task_latent_bank(
    task: str,
    args: argparse.Namespace,
    *,
    runtime: ModuleType | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load the z mapping consumed by the official task controller's ``latent`` method."""

    if runtime is None:
        runtime, _controller, _path = _load_task_controller_runtime(task)
    device = torch.device(device)
    latent_dir = _relocate_path(getattr(args, "latent_dir", None))
    if latent_dir is None:
        raise ValueError(f"{task} scene has no latent_dir")
    def one(directory: Any, filename: str, name: str) -> torch.Tensor:
        folder = _relocate_path(directory) if directory is not None else latent_dir
        if folder is None:
            raise ValueError(f"Missing latent directory for {name}")
        path = folder / f"{filename}.pkl"
        _reject_lfs_pointer(path)
        return _as_z(runtime._load_latent(folder, filename, device), device=device, name=name)

    def bank(directory: Any, filename: str, name: str) -> dict[int, torch.Tensor]:
        folder = _relocate_path(directory) if directory is not None else latent_dir
        if folder is None:
            raise ValueError(f"Missing latent directory for {name}")
        path = folder / f"{filename}.pkl"
        _reject_lfs_pointer(path)
        values = runtime._load_latent_bank(folder, filename, device)
        return {int(direction): _as_z(value, device=device, name=f"{name}[{direction}]") for direction, value in values.items()}

    if task == "carry_box":
        z = {
            name: one(latent_dir, f"z_{name}", name)
            for name in ("approach", "lift", "transport", "align", "lower", "place")
        }
        z["turn"] = bank(latent_dir, "z_turn", "turn")
        z["transport_turn"] = bank(latent_dir, "z_transport_turn", "transport_turn")
        z["get_up"] = _load_get_up(runtime, getattr(args, "get_up_latent", None), device)
        return z

    controller_mode = str(getattr(args, "controller_mode", "push-direct"))
    if controller_mode != "push-direct":
        raise ValueError(
            f"{task} oracle provider expects the official direct-push launcher, got controller_mode={controller_mode!r}"
        )
    z: dict[str, Any] = {"push_direct": one(latent_dir, "z_push_direct", "push_direct")}
    turn_dir = getattr(args, "direct_push_turn_latent_dir", None)
    if turn_dir is not None:
        z["direct_turn"] = bank(turn_dir, "z_push_turn", "direct_turn")
        z["direct_approach"] = one(turn_dir, "z_approach", "direct_approach")
        z["direct_approach_turn"] = bank(turn_dir, "z_turn", "direct_approach_turn")
    optional = (
        ("direct_push_stop_latent_dir", "direct_stop", "z_push_stop"),
        ("direct_push_backoff_latent_dir", "direct_backoff", "z_backoff"),
        ("direct_push_recovery_latent_dir", "push_recovery", "z_push_transport"),
        ("direct_push_contact_acquire_latent_dir", "push_contact_acquire", "z_push_direct"),
    )
    align_pivot_dir = getattr(args, "direct_push_align_pivot_latent_dir", None)
    if align_pivot_dir is not None:
        z["direct_align_pivot"] = bank(align_pivot_dir, "z_turn", "direct_align_pivot")
    for arg_name, key, filename in optional:
        directory = getattr(args, arg_name, None)
        if directory is not None:
            z[key] = one(directory, filename, key)
    z["get_up"] = _load_get_up(runtime, getattr(args, "get_up_latent", None), device)
    stand_path = getattr(args, "get_up_stand_latent", None)
    if stand_path is not None:
        resolved = _relocate_path(stand_path)
        _reject_lfs_pointer(resolved)
        z["get_up_stand"] = _as_z(
            runtime._load_get_up_latent(resolved, device)[-1:], device=device, name="get_up_stand"
        )
    return z


def _read_recorded_z(path_value: Any, *, device: torch.device) -> tuple[torch.Tensor, Path, int]:
    path = _relocate_path(path_value)
    if path is None:
        raise ValueError("recorded_dynamic requires the source --episode-file")
    _reject_lfs_pointer(path)
    with h5py.File(path, "r") as h5:
        if "actions/z" not in h5:
            raise KeyError(f"Recorded episode {path} has no actions/z dataset")
        raw = np.asarray(h5["actions/z"][...], dtype=np.float32)
        expected = int(h5.attrs.get("num_steps", raw.shape[0]))
        if raw.ndim != 2 or raw.shape[1] != Z_DIM or raw.shape[0] != expected:
            raise ValueError(
                f"Recorded actions/z must have exact shape [num_steps, {Z_DIM}], "
                f"got {raw.shape} with num_steps={expected}"
            )
        if raw.shape[0] == 0 or not np.isfinite(raw).all():
            raise ValueError(f"Recorded actions/z is empty or non-finite in {path}")
    return torch.as_tensor(raw, device=device, dtype=torch.float32), path, expected


class ZProvider:
    """Unified reset/select/update protocol for a rollout's per-frame latent."""

    def __init__(
        self,
        mode: str,
        task: str,
        *,
        device: torch.device | str = "cpu",
        fixed_z: Any = None,
        recorded_z: Any = None,
        source_path: Path | None = None,
        controller: Any = None,
        controller_class: type | None = None,
        controller_args: argparse.Namespace | None = None,
        z_bank: Mapping[str, Any] | None = None,
        policy: Any = None,
        module: ModuleType | None = None,
        selector: Callable[..., Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if mode not in PROVIDER_MODES:
            raise ValueError(f"z provider mode must be one of {PROVIDER_MODES}, got {mode!r}")
        self.mode = mode
        self.task = task
        self.device = torch.device(device)
        self.fixed_z = None if fixed_z is None else _as_z(fixed_z, device=self.device, name="fixed_z")
        self.recorded_z = None if recorded_z is None else _as_z(
            recorded_z, device=self.device, name="recorded_z", allow_sequence=True
        )
        self.source_path = source_path
        self.controller = controller
        self.controller_class = controller_class
        self.args = controller_args
        self.z_bank = dict(z_bank or {})
        candidate_policy = getattr(policy, "model", policy)
        self.policy = candidate_policy
        self.module = module
        self.selector = selector
        self._cursor = 0
        self._pending_update = False
        self._last_z: torch.Tensor | None = None
        self._last_mode: str | None = None
        self._last_policy_observation: Mapping[str, torch.Tensor] | None = None
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.metadata.update({
            "provider_mode": mode,
            "provider_source": self.metadata.get("provider_source", mode),
            "task": task,
            "controller_class": None if controller_class is None else f"{controller_class.__module__}.{controller_class.__qualname__}",
            "controller_module_path": self.metadata.get("controller_module_path"),
            "recorded_source_path": None if source_path is None else str(source_path),
            "recorded_source_sha256": _file_hash_if_present(source_path),
            "recorded_source_length": None if self.recorded_z is None else int(self.recorded_z.shape[0]),
            "latent_bank_sha256": _latent_fingerprints(self.z_bank) if self.z_bank else {},
            "runtime_environment": dict(self.metadata.get("runtime_environment", {})),
            "controller_environment": dict(self.metadata.get(
                "controller_environment", self.metadata.get("runtime_environment", {})
            )),
        })

    @property
    def current_z(self) -> torch.Tensor | None:
        return self._last_z

    @property
    def current_mode(self) -> str | None:
        return self._last_mode

    @property
    def current_policy_observation(self) -> Mapping[str, torch.Tensor] | None:
        return self._last_policy_observation

    def reset(self) -> None:
        self._cursor = 0
        self._pending_update = False
        self._last_z = None
        self._last_mode = None
        self._last_policy_observation = None
        if self.mode == "teacher_oracle_dynamic":
            if self.controller is None:
                raise RuntimeError("teacher_oracle_dynamic has no task controller")
            with _temporary_environment(self.metadata["controller_environment"]):
                self.controller.reset()
        elif self.mode == "nonprivileged_dynamic" and self.selector is not None:
            reset = getattr(self.selector, "reset", None)
            if callable(reset):
                reset()
        self.metadata["selected_steps"] = 0
        self.metadata["last_mode"] = None
        self.metadata["last_step_index"] = None

    def select(
        self,
        step: int,
        *,
        observation: Mapping[str, torch.Tensor],
        metrics: Mapping[str, float | bool] | None = None,
        base_rotation: Any = None,
        box_direction: Any = None,
        goal_direction: Any = None,
        legal_observation: Mapping[str, torch.Tensor] | None = None,
        command: Any = None,
    ) -> tuple[Mapping[str, torch.Tensor], torch.Tensor, str]:
        if self._pending_update:
            raise RuntimeError("Call ZProvider.update(post_metrics, goal_height) before selecting the next frame")
        index = int(step)
        if index != self._cursor:
            raise ValueError(f"ZProvider expected frame {self._cursor}, received {index}")
        if self.mode == "teacher_oracle_dynamic":
            if self.controller is None or self.policy is None:
                raise RuntimeError("teacher_oracle_dynamic requires the original controller and Teacher policy")
            if metrics is None or base_rotation is None or box_direction is None or goal_direction is None:
                raise ValueError("teacher_oracle_dynamic needs current pre-step metrics and directions")
            rotation = _rotation_matrix(base_rotation)
            policy_observation, selected_z, mode = self.controller.latent(
                self.policy,
                dict(observation),
                dict(metrics),
                base_rotation=rotation,
                box_direction=np.asarray(box_direction, dtype=np.float64),
                goal_direction=np.asarray(goal_direction, dtype=np.float64),
                z=self.z_bank,
            )
            selected_z = _as_z(selected_z, device=self.device, name="selected oracle z")
            self._pending_update = True
        elif self.mode == "recorded_dynamic":
            if self.recorded_z is None:
                raise RuntimeError("recorded_dynamic has no HDF5 latent sequence")
            if index >= int(self.recorded_z.shape[0]):
                raise IndexError(
                    f"recorded_dynamic exhausted after {self.recorded_z.shape[0]} HDF5 frames; "
                    "it will not wrap or reuse the final z"
                )
            selected_z = self.recorded_z[index : index + 1]
            policy_observation = observation
            mode = "recorded_dynamic"
            self._pending_update = True
        elif self.mode == "fixed_reward_z":
            if self.fixed_z is None:
                raise RuntimeError("fixed_reward_z has no latent")
            selected_z = self.fixed_z
            policy_observation = observation
            mode = "fixed_reward_z"
            self._pending_update = True
        else:
            if self.selector is None:
                raise NotImplementedError(
                    "nonprivileged_dynamic requires a selector callback; it receives only "
                    "legal_observation and command, never privileged metrics or teacher observations"
                )
            if legal_observation is None:
                raise ValueError("nonprivileged_dynamic requires legal_observation")
            # Do not forward metrics, teacher observations, directions, or any GT state.
            result = self.selector(
                legal_observation=legal_observation,
                command=command,
                step=index,
                previous_z=self._last_z,
            )
            if isinstance(result, tuple):
                selected_z, mode = result
            else:
                selected_z, mode = result, "nonprivileged_dynamic"
            selected_z = _as_z(selected_z, device=self.device, name="nonprivileged selected z")
            policy_observation = legal_observation
            self._pending_update = True

        self._last_z = selected_z
        self._last_mode = str(mode)
        self._last_policy_observation = policy_observation
        self._cursor += 1
        self.metadata["selected_steps"] = self._cursor
        self.metadata["last_step_index"] = index
        self.metadata["last_mode"] = str(mode)
        if self.controller is not None:
            self.metadata["controller_phase"] = str(getattr(self.controller, "phase", "unknown"))
        return policy_observation, selected_z, str(mode)

    def update(self, post_metrics: Mapping[str, float | bool], goal_height: float) -> None:
        if not self._pending_update:
            raise RuntimeError("ZProvider.update called without a matching select")
        if self.mode == "teacher_oracle_dynamic":
            self.controller.update(dict(post_metrics), goal_height=float(goal_height))
            self.metadata["controller_phase"] = str(getattr(self.controller, "phase", "unknown"))
        self._pending_update = False


def _rotation_matrix(value: Any) -> np.ndarray:
    rotation = np.asarray(value, dtype=np.float64)
    if rotation.shape == (3, 3):
        return rotation
    if rotation.shape == (4,):
        # MuJoCo stores free-joint quaternions as w, x, y, z.
        w, x, y, z = rotation
        return np.asarray([
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ], dtype=np.float64)
    raise ValueError(f"base_rotation must be 3x3 or a wxyz quaternion, got {rotation.shape}")


def _mode_from_args(args: argparse.Namespace) -> str:
    for name in ("z_provider", "z_provider_mode", "latent_mode", "z_mode"):
        value = getattr(args, name, None)
        if value is not None:
            return str(value)
    return "fixed_reward_z"


def make_z_provider(
    args: argparse.Namespace,
    scene: Mapping[str, Any],
    initial: Mapping[str, Any],
    device: torch.device | str,
    *,
    policy: Any = None,
    fixed_z: Any = None,
    selector: Callable[..., Any] | None = None,
) -> ZProvider:
    """Construct a per-frame provider from rollout args and recorded scene metadata."""

    task = str(getattr(args, "task", "")).lower().replace("-", "_")
    mode = _mode_from_args(args)
    if mode not in PROVIDER_MODES:
        raise ValueError(f"Unsupported z provider mode {mode!r}")
    device = torch.device(device)
    if policy is None:
        policy = getattr(args, "teacher_policy", None)
    if fixed_z is None:
        fixed_z = getattr(args, "fixed_z", None)
    if mode == "nonprivileged_dynamic":
        # This provider must not even inspect simulation scene/reset metadata.
        selector = selector or getattr(args, "nonprivileged_z_selector", None)
        return ZProvider(mode, task, device=device, selector=selector,
                         metadata={"provider_source": "legal_observation_selector",
                                   "privileged_inputs": False})
    runtime_env = load_task_runtime_environment(task, scene, initial)
    metadata: dict[str, Any] = {
        "provider_source": mode,
        "runtime_environment": runtime_env,
        "controller_environment": runtime_env,
        "asset_root": str(ASSET_ROOT.resolve()),
    }

    if mode == "fixed_reward_z":
        if fixed_z is None:
            latent_path = _relocate_path(getattr(args, "latent_file", None))
            if latent_path is None:
                raise ValueError("fixed_reward_z requires --latent-file or fixed_z")
            _reject_lfs_pointer(latent_path)
            fixed_z = np.load(latent_path, allow_pickle=False)
            metadata["provider_source"] = "fixed_reward_latent_file"
            metadata["fixed_latent_path"] = str(latent_path)
            metadata["fixed_latent_sha256"] = _sha256(latent_path)
        return ZProvider(mode, task, device=device, fixed_z=fixed_z, metadata=metadata)

    if mode == "recorded_dynamic":
        source_path = _relocate_path(getattr(args, "episode_file", None))
        recorded_z, source_path, length = _read_recorded_z(source_path, device=device)
        metadata.update({
            "provider_source": "source_episode_actions_z",
            "recorded_source_path": str(source_path),
            "recorded_source_length": length,
            "recorded_dataset": "actions/z",
        })
        return ZProvider(mode, task, device=device, recorded_z=recorded_z,
                         source_path=source_path, metadata=metadata)

    with _temporary_environment(runtime_env):
        runtime, controller_class, launcher_path = _load_task_controller_runtime(task)
        task_args = load_task_controller_args(task, scene, runtime=runtime)
        z_bank = load_task_latent_bank(task, task_args, runtime=runtime, device=device)
        dt = float(getattr(task_args, "control_dt", 0.02))
        controller = controller_class(task_args, dt=dt)

    if policy is None:
        raise ValueError(
            "teacher_oracle_dynamic requires policy=TeacherQuery.model so the official "
            "controller can project blended z values"
        )
    controller_dir_keys = sorted(key for key in vars(task_args) if key.endswith("_latent_dir") or key == "latent_dir")
    metadata.update({
        "provider_source": "official_task_controller",
        "controller_module_path": str(launcher_path),
        "controller_args_source": "scene_parameters_json_plus_task_parser_defaults",
        "controller_latent_directories": {
            key: None if getattr(task_args, key, None) is None else str(getattr(task_args, key))
            for key in controller_dir_keys
        },
        "runtime_environment": runtime_env,
        "controller_environment": runtime_env,
        "asset_root": str(ASSET_ROOT.resolve()),
    })
    for name in ("latent_dir", "get_up_latent", "get_up_stand_latent"):
        path = getattr(task_args, name, None)
        if path is not None:
            metadata[f"{name}_sha256"] = _file_hash_if_present(path)
    return ZProvider(
        mode,
        task,
        device=device,
        controller=controller,
        controller_class=controller_class,
        controller_args=task_args,
        z_bank=z_bank,
        policy=policy,
        module=runtime,
        metadata=metadata,
    )


__all__ = [
    "PROVIDER_MODES",
    "ZProvider",
    "load_task_controller_args",
    "load_task_latent_bank",
    "load_task_runtime_environment",
    "make_z_provider",
]
