from __future__ import annotations

import atexit
import json
import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from humanoidverse.utils.helpers import D435I_CONFIG


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.ndim and value.shape[0] == 1:
        value = value[0]
    return value.copy()


def _float32(value: Any) -> np.ndarray:
    return _numpy(value).astype(np.float32, copy=False)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def depth_m_to_uint16(depth: np.ndarray) -> np.ndarray:
    """The recorded millimeter contract, also used before online preprocessing."""
    valid = np.isfinite(depth) & (depth > 0.0)
    safe = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    millimeters = np.rint(np.clip(safe, 0.0, np.iinfo(np.uint16).max / 1000.0) * 1000.0)
    result = np.zeros(depth.shape, dtype=np.uint16)
    result[valid] = np.maximum(millimeters[valid], 1.0).astype(np.uint16)
    return result


class ObjectStateSuccess:
    """The recorder's strict physical predicate, reusable without writing a dataset."""

    def __init__(self, task: str, post_success_steps: int = 100):
        self.task = task
        self.post_success_steps = post_success_steps
        self.reset_success()

    def reset_success(self) -> None:
        self._success_steps = 0
        self._post_success_steps = 0
        self._success_required_steps = 0
        self.success = False

    @property
    def post_success_complete(self) -> bool:
        return self.success and self._post_success_steps >= self.post_success_steps

    def update_success(self, metrics: dict[str, Any], controller: Any, *, goal_height: float) -> None:
        was_success = self.success
        args = controller.args
        root_height = float(metrics["root_height"])
        fallen = root_height < args.fall_root_height or (
            float(metrics["pelvis_up_z"]) < args.fall_upright_threshold
            and root_height < args.fall_tilted_root_height
        )
        if self.task == "carry_box":
            if hasattr(controller, "terminal_radius"):
                # Formal height-banded Carry uses its strict 3D terminal predicate.
                height_error = abs(float(metrics["object_height"]) - controller.target_box_z)
                ready = (
                    np.hypot(float(metrics["goal_distance"]), height_error) < controller.terminal_radius
                    and float(metrics["object_speed"]) <= controller.terminal_speed
                    and float(metrics["box_upright"]) >= 0.90
                )
                required_steps = controller.terminal_steps_required
            else:
                height_error = abs(float(metrics["object_height"]) - goal_height)
                ready = (
                    float(metrics["goal_distance"]) <= args.place_success_distance
                    and height_error <= args.place_success_height
                    and float(metrics["object_speed"]) <= args.place_success_speed
                    and float(metrics["box_upright"]) >= args.place_success_upright
                    and not bool(metrics["bilateral_contact"])
                )
                required_steps = args.place_success_steps
        else:
            # Push and Kick share the original PushController success criteria.
            ready = (
                float(metrics["goal_distance"]) <= args.push_success_distance
                and float(metrics["object_speed"]) <= args.push_success_speed
                and float(metrics["lift"]) <= args.push_max_lift
                and float(metrics["box_upright"]) >= args.push_upright_min
            )
            required_steps = args.push_success_steps
        self._success_steps = self._success_steps + 1 if ready and not fallen else 0
        self._success_required_steps = required_steps
        self.success = self._success_steps >= required_steps
        if not self.success or not was_success:
            self._post_success_steps = 0
        else:
            self._post_success_steps = min(
                self._post_success_steps + 1,
                self.post_success_steps,
            )


class ObjectStateRecorder(ObjectStateSuccess):
    def __init__(
        self,
        dataset_root: str | Path,
        *,
        task: str,
        metadata: dict[str, Any],
        actor: Any,
        chunk_size: int = 64,
        post_success_steps: int = 100,
    ) -> None:
        self.task = task
        self.task_dir = Path(dataset_root) / task
        self.task_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = metadata
        self._actor = actor
        self.chunk_size = chunk_size
        self.post_success_steps = int(post_success_steps)
        if self.post_success_steps < 0:
            raise ValueError("post_success_steps must be nonnegative")
        self._file: h5py.File | None = None
        self._episode_index = self._next_episode_index() - 1
        self.start_episode()
        atexit.register(
            self.close,
            termination_reason="process_exit",
            truncated=True,
        )

    def _next_episode_index(self) -> int:
        indices = [
            int(path.stem.removeprefix("episode_"))
            for path in self.task_dir.glob("episode_*.h5")
        ]
        return max(indices, default=-1) + 1

    def _write_metadata(self) -> None:
        attrs = self._file.attrs
        attrs["task"] = self.task
        attrs["episode_id"] = f"{self.task}_{self._episode_index:06d}"
        attrs["schema_version"] = 3
        if os.environ.get("UFO_EVAL_RESULT"):
            attrs["collection_estimator"] = os.environ.get("UFO_STATE_ESTIMATOR", "")
            attrs["collection_teacher_probability"] = float(os.environ.get("UFO_OBJECT_TEACHER_PROB", "0"))
            attrs["collection_manifest"] = os.environ.get("UFO_EXPERIMENT_MANIFEST", "")
            attrs["collection_code_commit"] = os.environ.get("UFO_EXPERIMENT_COMMIT", "")
            estimator = os.environ.get("UFO_STATE_ESTIMATOR", "")
            attrs["collection_estimator_sha256"] = hashlib.sha256(Path(estimator).read_bytes()).hexdigest() if estimator else ""
            attrs["policy_context_source_mapping"] = json.dumps({0: "estimated", 1: "oracle_teacher"})
            attrs["raw_object_context_source"] = "pre-replacement physical simulator observation"
            attrs["dynamics_sync"] = "control_boundary_forward_v2"
        attrs["observation_schema"] = json.dumps(
            {
                "state": "float32 raw observation state[0:64]",
                "last_action": "float32 raw observation last_action",
                "history_actor": "float32 raw observation history_actor",
                "privileged_self": "float32 raw privileged_state[0:463]",
                "object_context": "float32 raw state[64:98]",
                "policy_state_context": "float32 actual policy state[64:98]",
                "policy_privileged_context": (
                    "float32 actual policy privileged_state[463:497]"
                ),
            },
            sort_keys=True,
        )
        attrs["observation_reconstruction"] = json.dumps(
            {
                "raw_state": ["state", "object_context"],
                "raw_privileged_state": ["privileged_self", "object_context"],
                "policy_state": ["state", "policy_state_context"],
                "policy_privileged_state": [
                    "privileged_self",
                    "policy_privileged_context",
                ],
            },
            sort_keys=True,
        )
        attrs["discontinuity_definition"] = (
            "bitmask on the first pre-control sample after an event; "
            "physical resets start a new episode"
        )
        attrs["physical_contact_order"] = json.dumps(("left", "right"))
        attrs["physical_contact_source"] = "_physical_hand_contacts"
        attrs["sample_timing"] = (
            "pre-control depth, state and main Actor action; "
            "action is applied during the following physics substeps"
        )
        attrs["discontinuity_kind_mapping"] = json.dumps(
            {1: "goal_change", 2: "box_relocation", 4: "forced_fall"},
            sort_keys=True,
        )
        attrs["post_success_steps"] = self.post_success_steps
        attrs["post_success_definition"] = (
            "additional consecutive update_success calls after strict success; "
            "the physical success predicate must remain true"
        )
        attrs["checkpoint_path"] = str(self.metadata["checkpoint_path"])
        attrs["actor_prompt_source"] = "main_actor_forward_input"
        attrs["success_definition"] = "final_physical_window_v1"
        seed = self.metadata.get("seed")
        attrs["seed"] = -1 if seed is None else int(seed)
        attrs["seed_known"] = np.uint8(seed is not None)
        attrs["control_dt"] = float(self.metadata["control_dt"])
        attrs["physics_dt"] = float(self.metadata["physics_dt"])
        attrs["camera_name"] = D435I_CONFIG.name
        attrs["camera_parent_body"] = D435I_CONFIG.parent_body
        attrs["camera_position"] = tuple(D435I_CONFIG.pos)
        attrs["camera_quaternion"] = tuple(D435I_CONFIG.quat)
        attrs["camera_quaternion_order"] = D435I_CONFIG.quaternion_order
        attrs["camera_fovy"] = D435I_CONFIG.fovy
        attrs["camera_width"] = D435I_CONFIG.width
        attrs["camera_height"] = D435I_CONFIG.height
        capture_types = (
            ("rgb", "depth", "segmentation")
            if self.metadata["render_rgb"]
            else ("depth", "segmentation")
        )
        attrs["camera_data_types"] = json.dumps(capture_types)
        attrs["camera_render_texture_flag"] = D435I_CONFIG.use_textures
        attrs["camera_render_shadow_flag"] = D435I_CONFIG.use_shadows
        attrs["camera_color_flags_scope"] = (
            "rgb only; depth and segmentation use segment/idcolor"
        )
        attrs["camera_enabled_geom_groups"] = tuple(D435I_CONFIG.enabled_geom_groups)
        attrs["model_depth_clip_min_m"] = D435I_CONFIG.depth_clip_min_m
        attrs["model_depth_clip_max_m"] = D435I_CONFIG.depth_clip_max_m
        attrs["model_depth_normalization_max_m"] = (
            D435I_CONFIG.depth_normalization_max_m
        )
        attrs["model_depth_processed_output_size"] = tuple(
            D435I_CONFIG.depth_output_size
        )
        attrs["depth_unit"] = "millimeter"
        attrs["depth_processing"] = (
            "raw uint16 millimeters; no model clip, resize, or normalization"
        )
        attrs["depth_invalid_encoding"] = (
            "0=invalid/nonpositive/nonfinite; valid values are rounded millimeters "
            "saturated to uint16 range"
        )
        attrs["position_coordinate_frame"] = "world"
        attrs["velocity_coordinate_frame"] = "world"
        attrs["position_unit"] = "meter"
        attrs["linear_velocity_unit"] = "meter_per_second"
        attrs["angular_velocity_unit"] = "radian_per_second"
        attrs["quaternion_order"] = D435I_CONFIG.quaternion_order
        attrs["box_size"] = self.metadata["box_size"]
        attrs["box_mass"] = float(self.metadata["box_mass"])
        attrs["configured_initial_distance"] = float(
            self.metadata.get("initial_distance", np.nan)
        )
        attrs["scene_parameters_json"] = json.dumps(
            self.metadata.get("scene_parameters", {}),
            sort_keys=True,
            default=_json_default,
        )
        attrs["phase_mapping"] = "{}"
        attrs["mode_mapping"] = "{}"
        attrs["success_unknown_value"] = np.int8(-1)
        attrs["success"] = np.int8(-1)
        attrs["goal_position_coordinate_frame"] = "world"
        attrs["object_position_reference"] = (
            "free-joint/body origin; box geom offset is recorded in scene_parameters_json"
        )
        attrs["joint_target_unit"] = "radian"
        attrs["termination_reason"] = "running"
        attrs["num_steps"] = 0
        attrs["ever_completed"] = np.uint8(0)
        attrs["finalized"] = np.uint8(0)

    def start_episode(self) -> None:
        if self._file is not None:
            raise RuntimeError("finish the current episode before starting another")
        self._episode_index += 1
        while True:
            path = self.task_dir / f"episode_{self._episode_index:06d}.h5"
            try:
                self._file = h5py.File(path, "x")
                break
            except FileExistsError:
                self._episode_index = self._next_episode_index()
        self._datasets: dict[str, h5py.Dataset] = {}
        self._pending: dict[str, list[np.ndarray]] = {}
        self._phase_ids: dict[str, int] = {}
        self._mode_ids: dict[str, int] = {}
        self._steps = 0
        self._written = 0
        self.ever_completed = False
        self.reset_success()
        self.actor_prompt = None
        self._write_metadata()

    def _capture_actor_prompt(self, _actor: Any, inputs: tuple[Any, ...]) -> None:
        self.actor_prompt = inputs[1].detach().clone()

    def __enter__(self) -> ObjectStateRecorder:
        self._actor_prompt_hook = self._actor.register_forward_pre_hook(self._capture_actor_prompt)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self._actor_prompt_hook.remove()
        if self._file is not None:
            if exc_type is None:
                reason = "process_exit"
            elif issubclass(exc_type, KeyboardInterrupt) or (
                issubclass(exc_type, SystemExit) and exc_value.code in (None, 0)
            ):
                reason = "manual_exit"
            else:
                reason = "exception"
            try:
                self.close(termination_reason=reason, truncated=True)
            except Exception:
                if exc_type is None:
                    raise
                if self._file is not None:
                    try:
                        self._file.close()
                    except Exception:
                        pass
                    self._file = None
        return False

    @staticmethod
    def _flatten(values: Mapping[str, Any], prefix: str = ""):
        for key, value in values.items():
            name = f"{prefix}/{key}" if prefix else str(key)
            if isinstance(value, Mapping):
                yield from ObjectStateRecorder._flatten(value, name)
            else:
                yield name, _numpy(value)

    def _create_dataset(self, name: str, value: np.ndarray) -> None:
        group_name, _, field = name.rpartition("/")
        group = self._file.require_group(group_name) if group_name else self._file
        shape = value.shape
        chunks = (self.chunk_size, *shape) if shape else (self.chunk_size,)
        self._datasets[name] = group.create_dataset(
            field,
            shape=(0, *shape),
            maxshape=(None, *shape),
            chunks=chunks,
            compression="lzf",
            dtype=value.dtype,
        )
        self._pending[name] = []

    def _encode_label(self, value: Any, labels: dict[str, int]) -> np.ndarray:
        name = str(value)
        if name not in labels:
            labels[name] = len(labels)
        return np.asarray(labels[name], dtype=np.int16)

    def append(self, sample: dict[str, Any]) -> None:
        raw_observation = sample.pop("observation")
        policy_observation = sample.pop("policy_observation")
        raw_state = _float32(raw_observation["state"])
        raw_privileged_state = _float32(raw_observation["privileged_state"])
        policy_state = _float32(policy_observation["state"])
        policy_privileged_state = _float32(policy_observation["privileged_state"])
        sample["state"] = raw_state[:64]
        sample["last_action"] = _float32(raw_observation["last_action"])
        sample["history_actor"] = _float32(raw_observation["history_actor"])
        sample["privileged_self"] = raw_privileged_state[:463]
        sample["object_context"] = raw_state[64:98]
        sample["policy_state_context"] = policy_state[64:98]
        sample["policy_privileged_context"] = policy_privileged_state[463:497]
        sample["actions"] = {
            key: _float32(value) for key, value in sample["actions"].items()
        }

        depth = _numpy(sample.pop("depth_m"))
        depth_shape = (D435I_CONFIG.height, D435I_CONFIG.width)
        if depth.shape != depth_shape:
            raise ValueError(f"Expected depth {depth_shape}, got {depth.shape}")
        sample["depth_mm"] = depth_m_to_uint16(depth)
        sample["physical_contact"] = _numpy(sample["physical_contact"]).astype(
            np.uint8,
            copy=False,
        )
        sample["discontinuity"] = _numpy(sample["discontinuity"]).astype(
            np.uint8,
            copy=False,
        )
        sample["discontinuity_kind"] = _numpy(
            sample["discontinuity_kind"]
        ).astype(np.uint8, copy=False)
        if bool(sample["discontinuity_kind"].item()):
            self.reset_success()
        if str(sample["phase"]) in ("complete", "push_direct_stop") and not self.ever_completed:
            self.ever_completed = True
            self._file.attrs["ever_completed"] = np.uint8(1)
        sample["phase"] = self._encode_label(sample["phase"], self._phase_ids)
        sample["mode"] = self._encode_label(sample["mode"], self._mode_ids)
        sample["terminated"] = np.asarray(sample["terminated"], dtype=np.uint8)
        sample["truncated"] = np.asarray(sample["truncated"], dtype=np.uint8)
        sample["timestamp"] = np.asarray(sample["timestamp"], dtype=np.float64)
        values = dict(self._flatten(sample))

        if not self._datasets:
            for name, value in values.items():
                self._create_dataset(name, value)
            self._field_names = set(values)
        elif set(values) != self._field_names:
            raise ValueError("Episode sample fields changed during recording")

        if self._steps == 0:
            initial = {
                "initial_box_position": values["object/position"].tolist(),
                "initial_box_rotation": values["object/quaternion"].tolist(),
                "initial_robot_position": values["robot/position"].tolist(),
                "initial_robot_rotation": values["robot/quaternion"].tolist(),
                "initial_distance": float(
                    np.linalg.norm(
                        values["object/position"][:2] - values["robot/position"][:2]
                    )
                ),
                "goal_position": values["goal_position"].tolist(),
            }
            for key, value in initial.items():
                self._file.attrs[key] = value
            self._file.attrs["initial_conditions_json"] = json.dumps(initial)

        for name, value in values.items():
            self._pending[name].append(value)
        self._steps += 1
        if len(next(iter(self._pending.values()))) >= self.chunk_size:
            self._flush()

    def _write_label_maps(self) -> None:
        self._file.attrs["phase_mapping"] = json.dumps(
            {index: name for name, index in self._phase_ids.items()},
            sort_keys=True,
        )
        self._file.attrs["mode_mapping"] = json.dumps(
            {index: name for name, index in self._mode_ids.items()},
            sort_keys=True,
        )

    def _flush(self) -> None:
        if not self._pending or not next(iter(self._pending.values())):
            return
        count = len(next(iter(self._pending.values())))
        start, stop = self._written, self._written + count
        for name, values in self._pending.items():
            dataset = self._datasets[name]
            dataset.resize(stop, axis=0)
            dataset[start:stop] = np.stack(values)
            values.clear()
        self._written = stop
        self._file.attrs["num_steps"] = stop
        self._file.flush()

    def _set_last_value(self, name: str, value: int) -> None:
        encoded = np.asarray(value, dtype=self._datasets[name].dtype)
        if self._pending[name]:
            self._pending[name][-1] = encoded
        else:
            self._datasets[name][self._written - 1] = encoded

    def finish_episode(
        self,
        *,
        termination_reason: str = "environment_reset",
        truncated: bool = True,
    ) -> None:
        if self._file is None:
            return
        if self._steps and termination_reason == "task_complete":
            self._set_last_value("terminated", 1)
            self._set_last_value("truncated", 0)
        elif truncated and self._steps:
            self._set_last_value("truncated", 1)
        self._flush()
        self._write_label_maps()
        self._file.attrs["termination_reason"] = termination_reason
        self._file.attrs["num_steps"] = self._written
        self._file.attrs["ever_completed"] = np.uint8(self.ever_completed)
        normal_reasons = {
            "max_steps",
            "task_complete",
            "environment_reset",
            "normal_exit",
        }
        datasets = tuple(self._datasets.values())
        consistent = (
            bool(datasets)
            and self._steps > 0
            and self._written == self._steps
            and not any(self._pending.values())
            and all(dataset.shape and dataset.shape[0] == self._written for dataset in datasets)
        )
        normal_finish = termination_reason in normal_reasons and consistent
        self._file.attrs["success"] = int(self.success) if normal_finish else -1
        self._file.attrs["success_window_steps"] = self._success_steps
        self._file.attrs["success_hold_steps"] = self._success_required_steps
        self._file.attrs["post_success_steps_collected"] = self._post_success_steps
        self._file.attrs["finalized"] = np.uint8(normal_finish)
        self._file.flush()
        self._file.close()
        self._file = None

    def close(
        self,
        *,
        termination_reason: str = "normal_exit",
        truncated: bool = True,
    ) -> None:
        self.finish_episode(
            termination_reason=termination_reason,
            truncated=truncated,
        )
