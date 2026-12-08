"""Run Teacher/Student/DAgger with an explicit per-control-cycle ZProvider.

Oracle task scheduling is privileged; Student's action network receives only
legal observations and canonical z. Recorded z is a synchronization diagnostic.
The fixed-reward provider remains available for historical control experiments.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

IBFM = Path(__file__).resolve().parents[1]
REPO = IBFM.parent
if str(IBFM) not in sys.path:
    sys.path.insert(0, str(IBFM))

# Activate the byte-identical common FB overlay before importing any
# humanoidverse module that may load FBModel as a side effect.
from student.teacher_query import TeacherQuery, _activate_overlay

_activate_overlay("carry_box")
_FB_MODEL_MODULE = importlib.import_module("humanoidverse.agents.fb.model")
FB_MODEL_FILE = Path(_FB_MODEL_MODULE.__file__).resolve()
FB_MODEL_SHA256 = hashlib.sha256(FB_MODEL_FILE.read_bytes()).hexdigest()

import h5py
import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf

from humanoidverse.agents.buffers.object_state import ObjectStateRecorder
from humanoidverse.carry_goal_sim2sim import (
    BOX_BODY_NAME,
    BOX_GEOM_NAME,
    BOX_JOINT_NAME,
    CONTROL_DT,
    GOAL_GEOM_NAME,
    SIM_DT,
    ActorObservation,
    _actuator_indices,
    _build_model,
    _joint_addresses,
    _load_motion,
    _match_joint_parameter,
    _patch_mode15_joint_physics,
    _physical_hand_contacts,
    _render_d435i,
    _world_body_velocity,
)
from humanoidverse.utils.helpers import D435I_CONFIG
from humanoidverse.utils.robot_spec import load_robot_training_spec
from student.dataset import make_goal_command, preprocess_depth
from student.model import StudentActor
from student.z_provider import make_z_provider
from student.kick_guard import KickActionGuard

TASKS = ("push_box", "carry_box", "kick_box")
ACTION_DIM, Z_DIM, STATE_DIM = 29, 256, 64


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_sha256(path: Path) -> str:
    if path.is_file():
        return _sha256(path)
    model_dir = path / "model" if (path / "model" / "model.safetensors").is_file() else path
    digest = hashlib.sha256()
    for name in ("config.json", "init_kwargs.json", "model.safetensors"):
        file = model_dir / name
        if file.is_file():
            digest.update(name.encode("utf-8"))
            digest.update(bytes.fromhex(_sha256(file)))
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _relocate_recorded_path(raw: str | Path, option: str) -> Path:
    """Relocate a schema-3 absolute source path by its ``ibfm`` root."""
    value = str(raw).replace("\\", "/")
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    parts = [part for part in value.split("/") if part and part != "."]
    if "ibfm" in parts:
        relative = Path(*parts[parts.index("ibfm") + 1:])
        roots = [IBFM]
        if os.environ.get("IBFM_ASSET_ROOT"):
            roots.append(Path(os.environ["IBFM_ASSET_ROOT"]).expanduser())
        for root in roots:
            candidate = root / relative
            if candidate.is_file():
                with candidate.open("rb") as stream:
                    pointer = stream.read(80).startswith(b"version https://git-lfs.github.com/spec")
                if not pointer:
                    return candidate.resolve()
    raise FileNotFoundError(f"Cannot relocate recorded {option} path {raw!r} under this repository.")


def _load_scene_helpers():
    path = IBFM / "tasks/common/controller_snapshot/carry_base/controller_snapshot/carry_phased_sim2sim.py"
    spec = importlib.util.spec_from_file_location("_ibfm_rollout_scene", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load shared MuJoCo helpers at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _build_scene_model(task: str, robot_xml: Path, box_cfg: dict[str, Any], args: argparse.Namespace):
    kwargs = dict(
        render_size=args.render_size, enable_d435i=True, show_goal_marker=True,
        goal_marker_radius=float(args.goal_marker_radius),
    )
    if task != "carry_box":
        return _build_model(robot_xml, box_cfg, **kwargs)
    path = IBFM / "tasks/carry_box/z_aware_height_banded_sim2sim.py"
    spec = importlib.util.spec_from_file_location("_ibfm_rollout_zaware", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Carry support collision helper at {path}")
    zaware = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(zaware)
    scene_builder = SimpleNamespace(
        _build_model=_build_model, BOX_BODY_NAME=BOX_BODY_NAME, BOX_GEOM_NAME=BOX_GEOM_NAME,
    )
    zaware._install_platform_collision_filter(scene_builder)
    return scene_builder._build_model(robot_xml, box_cfg, **kwargs)


def _load_episode(path: Path, task: str) -> dict[str, Any]:
    with h5py.File(path, "r") as h5:
        recorded_task = h5.attrs.get("task", "")
        if isinstance(recorded_task, bytes):
            recorded_task = recorded_task.decode()
        if recorded_task and recorded_task != task:
            raise ValueError(f"Episode task={recorded_task!r} disagrees with --task={task!r}")
        required = (
            "state", "last_action", "history_actor", "robot/position", "robot/quaternion",
            "object/position", "object/quaternion", "goal_position",
        )
        missing = [name for name in required if name not in h5]
        if missing:
            raise KeyError(f"Episode {path} is missing schema-3 fields: {missing}")
        length = int(h5.attrs.get("num_steps", h5["state"].shape[0]))
        if length <= 0 or length != h5["state"].shape[0]:
            raise ValueError(f"Invalid episode length {length} in {path}")
        order = h5.attrs.get("quaternion_order", "wxyz")
        if isinstance(order, bytes):
            order = order.decode()
        if order not in ("wxyz", "xyzw"):
            raise ValueError(f"Unsupported quaternion order {order!r}")
        initial = json.loads(h5.attrs.get("initial_conditions_json", "{}"))
        scene = json.loads(h5.attrs.get("scene_parameters_json", "{}"))
        first = {
            "state": np.asarray(h5["state"][0], dtype=np.float32)[:STATE_DIM],
            "last_action": np.asarray(h5["last_action"][0], dtype=np.float32),
            "history_actor": np.asarray(h5["history_actor"][0], dtype=np.float32),
            "robot_pos": np.asarray(h5["robot/position"][0], dtype=np.float64),
            "robot_quat": np.asarray(h5["robot/quaternion"][0], dtype=np.float64),
            "object_pos": np.asarray(h5["object/position"][0], dtype=np.float64),
            "object_quat": np.asarray(h5["object/quaternion"][0], dtype=np.float64),
            "goal": np.asarray(h5["goal_position"][0], dtype=np.float64),
            "object_context": np.asarray(h5["object_context"][0], dtype=np.float32),
            "privileged_self": np.asarray(h5["privileged_self"][0], dtype=np.float32),
            "z": np.asarray(h5["actions/z"][0], dtype=np.float32),
            "raw_action": np.asarray(h5["actions/raw_action"][0], dtype=np.float32),
        }
    if not isinstance(scene, dict) or not isinstance(initial, dict):
        raise ValueError("scene_parameters_json and initial_conditions_json must be JSON objects")
    return {"length": length, "order": order, "scene": scene, "initial": initial, "first": first}


def _robot_training(config_value: str | Path, xml_value: str | Path):
    config_path = _relocate_recorded_path(config_value, "robot_config")
    xml_path = _relocate_recorded_path(xml_value, "robot_xml")
    config = OmegaConf.load(config_path)
    config["xml_path"] = str(xml_path)
    # load_robot_training_spec resolves xml_path from the YAML/CWD. Keep the
    # recorded RobotSpec and actuator settings while relocating only that path.
    with tempfile.TemporaryDirectory(prefix="ibfm-rollout-") as temp:
        replacement = Path(temp) / config_path.name
        OmegaConf.save(config, replacement)
        training = load_robot_training_spec(replacement)
    return training, xml_path


def _box_config(scene: dict[str, Any]) -> dict[str, Any]:
    stored = scene.get("box_config")
    if isinstance(stored, dict):
        return dict(stored)
    raise ValueError("Episode has no scene_parameters_json.box_config")


def _command(task: str, supplied: list[float] | None) -> np.ndarray:
    one_hot = np.eye(3, dtype=np.float32)[TASKS.index(task)]
    if supplied is not None:
        value = np.asarray(supplied, dtype=np.float32)
        if value.shape != (6,) or not np.isfinite(value).all() or not np.allclose(value[:3], one_hot):
            raise ValueError(f"--command must be [matching {task} one-hot, dx, dy, dz]")
        return value
    return np.asarray((*one_hot, 0.0, 0.0, 0.0), dtype=np.float32)


def _load_reward_z(path: Path) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(path)
    z = torch.as_tensor(np.load(path, allow_pickle=False), dtype=torch.float32)
    if z.ndim == 2 and z.shape[0] == 1:
        z = z[0]
    if z.shape != (Z_DIM,) or not torch.isfinite(z).all():
        raise ValueError(f"--latent-file must contain one finite reward z [{Z_DIM}]")
    return z.reshape(1, Z_DIM)


class DaggerSidecar:
    """Independent student_dagger_v1 episode consumable as a dataset episode."""

    def __init__(self, root: Path, task: str, episode: Path, metadata: dict[str, Any]):
        folder = root / task
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / episode.name
        self.file = h5py.File(self.path, "x")
        self.file.attrs["dataset_schema"] = "student_dagger_v1"
        self.file.attrs["schema_version"] = 1
        self.file.attrs["observation_schema"] = json.dumps({
            "state": "raw legal actor state[0:64]",
            "last_action": "pre-control normalized action",
            "history_actor": "legal actor observation history",
            "depth_mm": "raw D435i depth in millimeters",
            "actions/z": "per-frame canonical latent from the runtime ZProvider",
            "actions/raw_action": "same-z Teacher action label",
            "actions/actor_prompt": "same-z Teacher actor prompt label",
        }, sort_keys=True)
        self.file.attrs["sample_timing"] = "pre-control observations, labels, world state, and timestamp"
        self.file.attrs["num_steps"] = 0
        self.file.attrs["finalized"] = np.uint8(0)
        for key, value in metadata.items():
            self.file.attrs[key] = value if isinstance(value, (str, int, float, np.number)) else json.dumps(value, default=str)
        self.datasets: dict[str, h5py.Dataset] = {}
        self.length = 0

    def append(self, row: dict[str, Any]) -> None:
        for name, raw in row.items():
            value = np.asarray(raw)
            dataset = self.datasets.get(name)
            if dataset is None:
                group_name, _, field = name.rpartition("/")
                group = self.file.require_group(group_name) if group_name else self.file
                chunk = 1 if name == "depth_mm" else 64
                chunks = (chunk, *value.shape) if value.shape else (chunk,)
                dataset = group.create_dataset(
                    field, shape=(0, *value.shape), maxshape=(None, *value.shape),
                    chunks=chunks, compression="lzf", dtype=value.dtype,
                )
                self.datasets[name] = dataset
            dataset.resize(self.length + 1, axis=0)
            dataset[self.length] = value
        self.length += 1

    def close(self, success: bool, reason: str, *, finalized: bool) -> None:
        self.file.attrs["num_steps"] = self.length
        self.file.attrs["success"] = int(success)
        self.file.attrs["termination_reason"] = reason
        self.file.attrs["finalized"] = np.uint8(finalized and self.length > 0)
        self.file.flush()
        self.file.close()


def _restore_observer_history(observer: ActorObservation, history_actor: np.ndarray) -> None:
    widths = {"actions": ACTION_DIM, "base_ang_vel": 3, "dof_pos": ACTION_DIM,
              "dof_vel": ACTION_DIM, "projected_gravity": 3}
    history = np.asarray(history_actor, dtype=np.float32).reshape(-1)
    offset = 0
    for key in sorted(observer.history):
        width = widths[key]
        observer.history[key].copy_(torch.as_tensor(
            history[offset:offset + 4 * width].reshape(1, 4, width), device=observer.device,
        ))
        offset += 4 * width


def _student_step(model: StudentActor, obs: dict[str, torch.Tensor], z: torch.Tensor,
                  command: torch.Tensor, hidden: torch.Tensor | None):
    action, hidden = model(obs, z.unsqueeze(1), command.unsqueeze(1), hidden=hidden, return_hidden=True)
    if action.ndim == 3:
        action = action[:, -1]
    return action, hidden


@torch.inference_mode()
def run(args: argparse.Namespace) -> dict[str, Any]:
    run_started = time.perf_counter()
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    episode_path = args.episode_file.expanduser().resolve()
    record = _load_episode(episode_path, args.task)
    scene, initial, first = record["scene"], record["initial"], record["first"]
    initial_conditions_file = getattr(args, "initial_conditions", None)
    initial_conditions_override = None
    if initial_conditions_file is not None:
        initial_conditions_override = json.loads(initial_conditions_file.read_text())
        scene["initial_condition_seed"] = int(initial_conditions_override["seed"])
        scene["initial_distance"] = float(initial_conditions_override["initial_distance"])
        if "initial_box_height" in initial_conditions_override:
            initial["initial_box_position"][2] = float(initial_conditions_override["initial_box_height"])
        for name in ("goal_offset_x", "goal_offset_y"):
            if name in initial_conditions_override:
                scene[name] = float(initial_conditions_override[name])
        initial["goal_position"] = [
            initial["initial_box_position"][0] + float(scene["goal_offset_x"]),
            initial["initial_box_position"][1] + float(scene["goal_offset_y"]),
            float(scene["box_config"].get("ground_center_height", 0.185)),
        ]
        first["goal"] = np.asarray(initial["goal_position"], dtype=np.float64)
        args.initialization = "official_reset"
    args.z_provider = getattr(args, "z_provider", "fixed_reward_z")
    latent_path = args.latent_file.expanduser().resolve() if args.latent_file else None
    code_sha256 = _sha256(Path(__file__).resolve())
    latent_sha256 = _sha256(latent_path) if latent_path else None
    command_np = (
        make_goal_command(args.task, first["goal"], first["robot_pos"], first["robot_quat"])
        if args.episode_goal_command else _command(args.task, args.command)
    )
    command_source = "episode_goal_from_reset_pose" if args.episode_goal_command else (
        "external_override" if args.command is not None else "task_onehot_zero_displacement"
    )
    command = torch.as_tensor(command_np, device=device).reshape(1, 6)

    teacher = None
    student = None
    if args.mode in ("teacher", "dagger") or args.z_provider == "teacher_oracle_dynamic" or getattr(args, "diagnose_teacher", False):
        teacher = TeacherQuery.from_checkpoint(
            args.teacher_checkpoint, task=args.task, device=device, load_mode="actor_only"
        )
    if args.mode in ("student", "dagger"):
        student = StudentActor.from_checkpoint(args.student_checkpoint, device=device).eval()
    runtime_initial = {**initial, "initial_box_position": initial.get("initial_box_position", first["object_pos"].tolist())}
    provider = make_z_provider(args, scene, runtime_initial, device, policy=teacher.model if teacher else None)
    provider.reset()
    checkpoint_hashes = {}
    if teacher is not None:
        checkpoint_hashes["teacher"] = {
            "path": str(teacher.checkpoint_dir), "sha256": _checkpoint_sha256(teacher.checkpoint_dir),
        }
    if student is not None:
        student_path = args.student_checkpoint.expanduser().resolve()
        checkpoint_hashes["student"] = {
            "path": str(student_path), "sha256": _checkpoint_sha256(student_path),
        }

    robot_config = scene.get("robot_config")
    robot_xml = scene.get("robot_xml")
    if robot_config is None or robot_xml is None:
        raise ValueError("schema-3 scene_parameters_json must include robot_config and robot_xml")
    training, robot_xml_path = _robot_training(robot_config, robot_xml)
    box_cfg = _box_config(scene)
    names = list(training.robot.control_joint_names)
    if len(names) != ACTION_DIM:
        raise ValueError(f"Expected 29 controlled joints, got {len(names)}")

    model = _build_scene_model(args.task, robot_xml_path, box_cfg, args)
    hand_ids = tuple(model.body(name).id for name in training.robot.hands)
    if len(hand_ids) != 2:
        raise ValueError(f"RobotSpec must provide left/right hands, got {training.robot.hands}")
    hand_friction = scene.get("hand_friction")
    if hand_friction is not None:
        for body_id in hand_ids:
            geoms = np.flatnonzero(model.geom_bodyid == int(body_id))
            model.geom_friction[geoms] = np.asarray(hand_friction, dtype=np.float64)
    if str(training.actuator.get("source")) == "yaml":
        _q, qvel = _joint_addresses(model, names)
        actuator = training.actuator["joints"]
        model.dof_armature[qvel] = [float(actuator[name]["armature"]) for name in names]
        model.dof_frictionloss[qvel] = [float(actuator[name]["friction"]) for name in names]
    else:
        _patch_mode15_joint_physics(model, names)

    data = mujoco.MjData(model)
    qpos, qvel = _joint_addresses(model, names)
    actuator_ids = _actuator_indices(model, names)
    defaults = np.asarray([training.default_joint_angles[name] for name in names], dtype=np.float64)
    kp = np.asarray([_match_joint_parameter(name, training.stiffness) for name in names])
    kd = np.asarray([_match_joint_parameter(name, training.damping) for name in names])
    effort = np.asarray(training.effort_limits, dtype=np.float64)
    limits = np.asarray([training.robot.joint_ranges[name] for name in names], dtype=np.float64)
    scale = np.asarray([training.action_scale_overrides.get(name, training.action_scale) for name in names])
    target_scale = scale * effort / kp
    action_clip = float(scene.get("action_clip", 5.0))

    root_joint = training.robot.free_joint
    if not root_joint:
        raise ValueError("RobotSpec has no floating root joint")
    root_joint_id = model.joint(root_joint).id
    root_qpos = int(model.jnt_qposadr[root_joint_id])
    box_body_id = model.body(BOX_BODY_NAME).id
    box_geom_id = model.geom(BOX_GEOM_NAME).id
    box_joint_id = model.joint(BOX_JOINT_NAME).id
    box_qpos = int(model.jnt_qposadr[box_joint_id])
    base_body_id = model.body(training.robot.base_body).id
    goal_geom_id = model.geom(GOAL_GEOM_NAME).id
    ground_height = float(box_cfg.get("ground_center_height", 0.185))
    lift_height = float(box_cfg.get("lift_height", 0.35))
    helpers = getattr(provider, "module", None) or _load_scene_helpers()
    motion, motion_path, motion_key = None, None, None
    initialization_mode = getattr(args, "initialization", None) or (
        "official_reset" if args.z_provider == "teacher_oracle_dynamic" else "recorded_pose"
    )
    if teacher is not None or initialization_mode == "official_reset":
        recorded_motion = Path(scene["motion_cache"])
        if not recorded_motion.is_absolute():
            recorded_project = next(parent for parent in Path(scene["robot_xml"]).parents if parent.name == "ibfm")
            recorded_motion = recorded_project / recorded_motion
        motion_path = _relocate_recorded_path(recorded_motion, "motion_cache")
        motion_key, motion = _load_motion(motion_path, int(scene.get("motion_id", 0)))

    # The recorded state stores qpos-default, in RobotSpec control-joint order.
    # Initialize qpos from frame zero only; do not replay the recorded motion.
    qorder = record["order"]
    data.qpos[root_qpos:root_qpos + 3] = first["robot_pos"]
    data.qpos[root_qpos + 3:root_qpos + 7] = first["robot_quat"] if qorder == "wxyz" else np.roll(first["robot_quat"], 1)
    initial_dof_pos = defaults + first["state"][:ACTION_DIM]
    data.qpos[qpos] = initial_dof_pos
    data.qpos[box_qpos:box_qpos + 3] = first["object_pos"]
    data.qpos[box_qpos + 3:box_qpos + 7] = first["object_quat"] if qorder == "wxyz" else np.roll(first["object_quat"], 1)
    data.qvel[:] = 0.0
    data.qvel[qvel] = first["state"][ACTION_DIM:2 * ACTION_DIM]
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)
    if initialization_mode == "official_reset":
        # HDF observation fields are float32 and cannot recover the exact
        # original joint/root state. Reuse the official initializer and its
        # original motion, plus full-precision reset metadata for box height.
        initial_dof_pos = helpers._initialise_state(
            model, data, motion, initial_frame=int(scene.get("initial_frame", 0)),
            initial_distance=float(scene["initial_distance"]), joint_names=names,
            qpos_addresses=qpos,
            preserve_root_object_relative_pose=scene.get("controller_mode") == "place-direct",
        )
        helpers._set_initial_box_center_height(
            model, data, qpos_address=box_qpos,
            qvel_address=int(model.jnt_dofadr[box_joint_id]),
            center_height=float(runtime_initial["initial_box_position"][2]),
        )
        helpers._apply_initial_lie_down(
            model, data, side=scene.get("start_fallen_side"),
            root_height=float(scene.get("start_fallen_root_height", 0.30)),
        )
    goal = np.asarray(initial.get("goal_position", first["goal"]), dtype=np.float64)
    model.geom_pos[goal_geom_id] = (float(goal[0]), float(goal[1]), 0.006)
    try:
        support_geom_id = model.geom("initial_box_support").id
    except KeyError:
        support_geom_id = -1
    if support_geom_id >= 0:
        support_body_id = int(model.geom_bodyid[support_geom_id])
        support_mocap_id = int(model.body_mocapid[support_body_id])
        if support_mocap_id >= 0:
            box_rotation = data.geom_xmat[box_geom_id].reshape(3, 3)
            box_extent_z = float(np.dot(np.abs(box_rotation[2]), model.geom_size[box_geom_id]))
            box_bottom = float(data.geom_xpos[box_geom_id, 2] - box_extent_z)
            data.mocap_pos[support_mocap_id, 2] = box_bottom - float(model.geom_size[support_geom_id, 2])
    mujoco.mj_forward(model, data)

    observer = ActorObservation(
        device=device, default_dof_pos=defaults, target_object_pos=goal,
        hand_contact_offsets=np.asarray(box_cfg["hand_contact_offsets"]),
        include_hand_spatial=bool(box_cfg.get("observe_hand_spatial", True)),
    )
    _restore_observer_history(observer, first["history_actor"])
    hysteresis = helpers.CapsuleBoxContactHysteresis(
        box_cfg, hand_body_ids=hand_ids, box_qpos_address=box_qpos,
        enter_distance=float(scene.get("contact_enter_distance", 0.045)),
        exit_distance=float(scene.get("contact_exit_distance", 0.060)),
    )
    contact_source = str(scene.get("contact_source", "physical"))
    metric_options = dict(
        base_body_id=base_body_id, box_body_id=box_body_id,
        box_qpos_address=box_qpos, goal=goal, ground_height=ground_height,
        lift_height=lift_height,
        push_standoff_distance=float(scene.get("push_standoff_distance", 0.55)),
    )
    if "hand_body_ids" in inspect.signature(helpers._controller_metrics).parameters:
        metric_options["hand_body_ids"] = hand_ids

    def metrics_now(contact):
        return helpers._controller_metrics(model, data, contact=contact, **metric_options)
    privileged_body_names: list[str] = []
    body_order_report: dict[str, Any] | None = None
    if teacher is not None:
        privileged_body_names = [str(name) for name in motion["body_names"]]
        robot_body_names = list(training.robot.body_names)
        motion_set = set(privileged_body_names)
        robot_order_subset = [name for name in robot_body_names if name in motion_set]
        body_order_report = {
            "motion_cache": str(motion_path),
            "motion_id": int(scene.get("motion_id", 0)),
            "motion_key": str(motion_key),
            "motion_body_names": privileged_body_names,
            "robot_spec_body_names": robot_body_names,
            "motion_order_matches_robot_spec_subset": privileged_body_names == robot_order_subset,
        }
        body_ids = [model.body(name).id for name in privileged_body_names]
        torso_body_id = model.body(training.torso_name).id

        def privileged(context: torch.Tensor) -> torch.Tensor:
            return helpers._build_privileged_state(
                model, data, body_ids=body_ids, torso_body_id=torso_body_id,
                object_context=context, device=device,
            )

    # Reuse ObjectStateRecorder's exact physical success hold-window logic.
    success_args = SimpleNamespace(**{
        key: scene.get(key, default) for key, default in {
            "fall_root_height": 0.30, "fall_upright_threshold": 0.20,
            "fall_tilted_root_height": 0.50,
        }.items()
    })
    success = SimpleNamespace(
        task=args.task, success=False, _success_steps=0, _post_success_steps=0,
        _success_required_steps=0, post_success_steps=0,
    )
    success_controller = SimpleNamespace(args=success_args)
    if args.task == "carry_box":
        recorded_env = scene.get("sampling_environment", {})
        success_controller.terminal_radius = float(
            scene.get("terminal_radius", recorded_env.get(
                "UFO_Z3D_TERMINAL_RADIUS", os.environ.get("UFO_Z3D_TERMINAL_RADIUS", 0.195)
            ))
        )
        success_controller.terminal_speed = float(
            scene.get("terminal_speed", recorded_env.get(
                "UFO_Z3D_TERMINAL_SPEED", os.environ.get("UFO_Z3D_TERMINAL_SPEED", 0.15)
            ))
        )
        success_controller.terminal_steps_required = int(
            scene.get("terminal_steps", recorded_env.get(
                "UFO_Z3D_TERMINAL_STEPS", os.environ.get("UFO_Z3D_TERMINAL_STEPS", 10)
            ))
        )
        success_controller.target_box_z = float(
            scene.get("target_box_z", scene.get("UFO_Z3D_TARGET_BOX_Z", goal[2]))
        )
    else:
        for key, default in {
            "push_success_distance": 0.20, "push_success_speed": 0.08,
            "push_max_lift": 0.15, "push_upright_min": 0.80,
            "push_success_steps": 25,
        }.items():
            setattr(success_args, key, scene.get(key, default))

    dagger = None
    trace = None
    renderer = (
        mujoco.Renderer(model, height=int(D435I_CONFIG.height), width=int(D435I_CONFIG.width))
        if student is not None or args.z_provider == "nonprivileged_dynamic" else None
    )
    camera_option = mujoco.MjvOption()
    camera_option.geomgroup[:] = 0
    camera_option.geomgroup[list(D435I_CONFIG.enabled_geom_groups)] = 1
    camera_option.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = bool(D435I_CONFIG.use_textures)

    current_action = first["last_action"].copy()
    if initialization_mode == "official_reset":
        current_action = np.clip((initial_dof_pos - defaults) / target_scale, -action_clip, action_clip)
    initial_qpos = data.qpos.copy()
    physics_identity = {
        "robot_xml": str(robot_xml_path), "robot_xml_sha256": _sha256(robot_xml_path),
        "initial_qpos_sha256": hashlib.sha256(initial_qpos.tobytes()).hexdigest(),
        "initial_qvel_sha256": hashlib.sha256(data.qvel.tobytes()).hexdigest(),
        "control_dt": CONTROL_DT, "sim_dt": SIM_DT,
        "kp": kp.tolist(), "kd": kd.tolist(), "effort": effort.tolist(),
        "target_scale": target_scale.tolist(), "joint_names": names,
        "joint_limits": limits.tolist(), "action_clip": action_clip,
        "normalize_action_to": float(training.normalize_action_to),
        "nq": model.nq, "nv": model.nv, "ngeom": model.ngeom,
    }
    substeps = round(CONTROL_DT / SIM_DT)
    steps = int(args.steps if args.steps is not None else record["length"])
    hidden = None
    last_metrics: dict[str, Any] = {}
    initial_observation_errors: dict[str, float] = {}
    initial_policy_errors: dict[str, float] = {}
    steps_executed = 0
    termination_reason = "max_steps" if args.steps is not None else "source_horizon"
    ever_fallen = False
    first_fall_time: float | None = None
    ever_success = False
    first_success_time: float | None = None
    action_delta_sq_sum = 0.0
    action_delta_value_count = 0
    previous_action = current_action.copy()
    kick_guard = (
        KickActionGuard(names, environment=provider.metadata["controller_environment"])
        if args.task == "kick_box" and args.z_provider == "teacher_oracle_dynamic"
        and getattr(args, "kick_guard", "match_task") != "off" else None
    )
    guard_modified_steps = 0
    guard_action_delta_sq = 0.0
    diagnostic_sums = {name: [0, 0.0, 0.0] for name in ("main_raw", "quiet_raw", "guarded_normalized")}
    first_persistent_action_error_time = None
    action_error_steps = 0
    first_success_lost_time = None
    previous_z = None
    previous_mode = None
    z_change_steps, mode_change_steps = [], []
    z_probe_rows = []
    probe_latents = []
    if student is not None and getattr(args, "z_probes", False):
        with h5py.File(episode_path, "r") as h5:
            recorded_z = np.asarray(h5["actions/z"], dtype=np.float32)
        # Valid recorded latents spanning this task's stream; never feed their
        # phase labels or object state to Student, and never advance its memory.
        for index in np.linspace(0, len(recorded_z) - 1, 8, dtype=int):
            value = torch.as_tensor(recorded_z[index], device=device).reshape(1, Z_DIM)
            if all(float(torch.linalg.vector_norm(value - old)) > 0.1 for old in probe_latents):
                probe_latents.append(value)
    rollout_started = time.perf_counter()
    try:
        if args.mode == "dagger":
            dagger = DaggerSidecar(
                args.dataset_root.expanduser().resolve(), args.task, episode_path,
                {"role": "T1-dynamic-provider-z-student_dagger_v1", "task": args.task,
                 "seed": args.seed, "command": command_np.tolist(), "command_source": command_source,
                 "source_episode": str(episode_path), "latent_file": str(latent_path),
                 "initial_conditions_override": initial_conditions_override,
                 "z_provider_type": args.z_provider,
                 "provider_source": provider.metadata["provider_source"],
                 "z_provider_metadata": provider.metadata,
                 "latent_sha256": latent_sha256, "code_sha256": code_sha256,
                 "checkpoint_sha256": checkpoint_hashes,
                 "teacher_body_order": body_order_report,
                 "guard_quiet_z": provider.z_bank["get_up_stand"][0].cpu().tolist() if kick_guard is not None else None,
                 "teacher_label_semantics": "main raw action at current Student state and identical provider z; auxiliary quiet/final guarded actions are diagnostics only",
                 "teacher_fb_model_file": str(FB_MODEL_FILE),
                 "teacher_fb_model_sha256": FB_MODEL_SHA256},
            )
        if args.output is not None:
            trace_root = args.output.expanduser().resolve().parent / (args.output.stem + "_trace")
            trace = DaggerSidecar(trace_root, args.task, episode_path, {
                "role": "dynamic_z_closed_loop_trace", "task": args.task,
                "z_provider_type": args.z_provider, "z_provider_metadata": provider.metadata,
                "checkpoint_sha256": checkpoint_hashes, "seed": args.seed,
                "source_episode": str(episode_path),
            })
            trace.file.attrs["dataset_schema"] = "student_closed_loop_v1"
        for step in range(steps):
            dof_pos, dof_vel = data.qpos[qpos].copy(), data.qvel[qvel].copy()
            base_lin, base_ang = _world_body_velocity(model, data, base_body_id)
            object_lin, object_ang = _world_body_velocity(model, data, box_body_id)
            physical = _physical_hand_contacts(model, data, box_geom_id=box_geom_id, hand_body_ids=hand_ids)
            approximate, surface_distance = hysteresis.update(data)
            contact = physical if contact_source == "physical" else approximate
            depth, depth_mm = None, None
            if renderer is not None:
                _rgb, depth_m, _visibility = _render_d435i(
                    renderer, data, render_rgb=False,
                    goal_geom_id=goal_geom_id, scene_option=camera_option,
                )
                depth_mm = np.zeros(depth_m.shape, dtype=np.uint16)
                valid_depth = np.isfinite(depth_m) & (depth_m > 0.0)
                depth_mm[valid_depth] = np.maximum(
                    np.rint(np.clip(depth_m[valid_depth], 0.0, 65.535) * 1000.0), 1.0
                ).astype(np.uint16)
                depth = preprocess_depth(depth_mm[None]).to(device).unsqueeze(0)
            raw_obs = observer.build(
                dof_pos=dof_pos, dof_vel=dof_vel, base_pos=data.xpos[base_body_id],
                base_quat_wxyz=data.xquat[base_body_id], base_ang_vel_world=base_ang,
                object_pos=data.qpos[box_qpos:box_qpos + 3],
                object_quat_wxyz=data.qpos[box_qpos + 3:box_qpos + 7],
                object_lin_vel=object_lin, object_ang_vel=object_ang,
                hand_body_pos=np.asarray([data.xpos[i] for i in hand_ids]),
                hand_body_quat_wxyz=np.asarray([data.xquat[i] for i in hand_ids]),
                hand_contact=contact, current_action=current_action,
            )
            teacher_obs = {key: value.clone() for key, value in raw_obs.items()}
            if teacher is not None:
                teacher_obs["privileged_state"] = privileged(raw_obs["state"][:, STATE_DIM:])
            if step == 0:
                # Audit reconstruction only; these stored labels never feed the Student.
                reconstructed = {
                    "state": raw_obs["state"][0, :STATE_DIM],
                    "last_action": raw_obs["last_action"][0],
                    "history_actor": raw_obs["history_actor"][0],
                    "object_context": raw_obs["state"][0, STATE_DIM:],
                }
                if teacher is not None:
                    reconstructed["privileged_self"] = teacher_obs["privileged_state"][0, :463]
                initial_observation_errors = {
                    key: float(np.max(np.abs(value.cpu().numpy() - first[key])))
                    for key, value in reconstructed.items()
                }
            student_obs = {
                "state": raw_obs["state"][:, :STATE_DIM].clone().unsqueeze(1),
                "last_action": raw_obs["last_action"].clone().unsqueeze(1),
                "history_actor": raw_obs["history_actor"].clone().unsqueeze(1),
                "depth": depth,
            }

            pre_metrics = metrics_now(contact)
            nonprivileged_provider = args.z_provider == "nonprivileged_dynamic"
            policy_obs, z, mode = provider.select(
                step, observation=student_obs if nonprivileged_provider else teacher_obs,
                metrics=None if nonprivileged_provider else pre_metrics,
                base_rotation=None if nonprivileged_provider else data.xmat[base_body_id].reshape(3, 3),
                box_direction=None if nonprivileged_provider else data.qpos[box_qpos:box_qpos + 2] - data.xpos[base_body_id, :2],
                goal_direction=None if nonprivileged_provider else goal[:2] - data.qpos[box_qpos:box_qpos + 2],
                legal_observation=student_obs, command=command,
            )
            if nonprivileged_provider:
                # Privileged Teacher labeling remains outside the legal skill
                # selector, using that selector's unchanged canonical z.
                policy_obs = teacher_obs
            z = z.to(device=device, dtype=torch.float32).reshape(1, Z_DIM)
            active_phase = str(getattr(getattr(provider, "controller", None), "phase", mode))
            intervention_start = getattr(args, "z_intervention_start", -1)
            if intervention_start <= step < intervention_start + getattr(args, "z_intervention_steps", 0):
                if not probe_latents:
                    raise ValueError("A z intervention requires --z-probes and valid recorded latents")
                z = probe_latents[args.z_intervention_index % len(probe_latents)]
            z_delta = float(torch.linalg.vector_norm(z - previous_z)) if previous_z is not None else 0.0
            z_changed = previous_z is not None and z_delta > 1e-4
            mode_changed = previous_mode is not None and mode != previous_mode
            if z_changed:
                z_change_steps.append(step)
            if mode_changed:
                mode_change_steps.append(step)
            previous_z, previous_mode = z.clone(), mode

            if probe_latents and (step == 0 or mode_changed or step % 250 == 0):
                original_hidden = hidden.clone() if hidden is not None else None
                probe_actions = []
                for probe_z in [z, *probe_latents]:
                    response, _ = _student_step(student, student_obs, probe_z, command, original_hidden)
                    probe_actions.append(response[0].cpu().numpy())
                z_probe_rows.append({
                    "step": step, "time_seconds": float(data.time), "mode": mode,
                    "phase": active_phase,
                    "hidden_reset": hidden is None,
                    "actions": [a.tolist() for a in probe_actions],
                    "z": [v[0].cpu().tolist() for v in [z, *probe_latents]],
                    "rmse_from_runtime_z": [float(np.sqrt(np.mean((a - probe_actions[0]) ** 2)))
                                             for a in probe_actions[1:]],
                })

            prompt = None
            student_raw = None
            teacher_raw = None
            hidden_before = hidden.clone() if hidden is not None else None
            if args.mode == "teacher":
                raw_action = teacher.query(policy_obs, z)
                action_to_execute = raw_action
            elif args.mode == "student":
                raw_action, hidden = _student_step(student, student_obs, z, command, hidden)
                action_to_execute = raw_action
                if getattr(args, "diagnose_teacher", False):
                    teacher_raw = teacher.query(policy_obs, z)
            else:
                student_raw, hidden = _student_step(student, student_obs, z, command, hidden)
                teacher_result = teacher.query_with_prompt(policy_obs, z)
                raw_action, prompt = teacher_result["action"], teacher_result["prompt"]
                raw_action = raw_action.reshape(1, ACTION_DIM)
                teacher_raw = raw_action
                action_to_execute = student_raw

            if step == 0:
                initial_policy_errors = {
                    "z": float(np.max(np.abs(z[0].cpu().numpy() - first["z"]))),
                    "raw_action": float(np.max(np.abs(action_to_execute[0].cpu().numpy() - first["raw_action"]))),
                }

            action = action_to_execute.reshape(1, ACTION_DIM)[0].detach().cpu().numpy()
            current_action = np.clip(action * float(training.normalize_action_to), -action_clip, action_clip)
            unguarded_action = current_action.copy()
            guard_diagnostics = {}
            teacher_current_action = None
            teacher_guard = copy.deepcopy(kick_guard) if kick_guard is not None and teacher_raw is not None else None
            student_quiet_raw = teacher_quiet_raw = None
            if kick_guard is not None:
                def quiet_action():
                    nonlocal student_quiet_raw
                    stand_z = provider.z_bank["get_up_stand"]
                    if args.mode == "teacher":
                        quiet_raw = teacher.query(helpers._masked_object_observation(teacher_obs), stand_z)
                    else:
                        quiet_raw, _ = _student_step(student, student_obs, stand_z, command, hidden_before)
                        student_quiet_raw = quiet_raw[0].cpu().numpy()
                    return np.clip(quiet_raw[0].cpu().numpy() * float(training.normalize_action_to), -action_clip, action_clip)

                current_action, guard_diagnostics = kick_guard.apply(
                    current_action, mode=mode, metrics=pre_metrics,
                    surface_distance=surface_distance, quiet_action_callable=quiet_action,
                )
            if teacher_raw is not None:
                teacher_current_action = np.clip(teacher_raw[0].cpu().numpy() * float(training.normalize_action_to), -action_clip, action_clip)
                if teacher_guard is not None:
                    def teacher_quiet_action():
                        nonlocal teacher_quiet_raw
                        quiet = teacher.query(helpers._masked_object_observation(teacher_obs), provider.z_bank["get_up_stand"])
                        teacher_quiet_raw = quiet[0].cpu().numpy()
                        return np.clip(teacher_quiet_raw * float(training.normalize_action_to), -action_clip, action_clip)
                    teacher_current_action, teacher_guard_diagnostics = teacher_guard.apply(
                        teacher_current_action, mode=mode, metrics=pre_metrics,
                        surface_distance=surface_distance, quiet_action_callable=teacher_quiet_action,
                    )
                    # Both guards start from exactly the Student runtime guard
                    # state. This is a same-state counterfactual, never executed.
                    assert guard_diagnostics == teacher_guard_diagnostics
                main_error = action_to_execute[0].cpu().numpy() - teacher_raw[0].cpu().numpy()
                errors = {"main_raw": main_error, "guarded_normalized": current_action - teacher_current_action}
                if student_quiet_raw is not None and teacher_quiet_raw is not None:
                    errors["quiet_raw"] = student_quiet_raw - teacher_quiet_raw
                for name, error in errors.items():
                    diagnostic_sums[name][0] += int(error.size)
                    diagnostic_sums[name][1] += float(np.square(error).sum())
                    diagnostic_sums[name][2] += float(np.abs(error).sum())
                # A declared action-disagreement diagnostic, not a physical
                # task failure or an intervention in the control algorithm.
                action_error_steps = action_error_steps + 1 if np.sqrt(np.mean(main_error ** 2)) > 0.1 else 0
                if action_error_steps >= 5 and first_persistent_action_error_time is None:
                    first_persistent_action_error_time = float(data.time) - 4 * CONTROL_DT
            guard_delta = current_action - unguarded_action
            guard_modified_steps += int(np.max(np.abs(guard_delta)) > 1e-7)
            guard_action_delta_sq += float(np.square(guard_delta).sum())
            action_delta = current_action - previous_action
            action_delta_sq_sum += float(np.square(action_delta).sum())
            action_delta_value_count += int(action_delta.size)
            previous_action = current_action.copy()
            q_target = np.clip(defaults + current_action * target_scale, limits[:, 0], limits[:, 1])
            # Canonical z, raw network output and final PD command remain
            # separate. No history reset occurs merely because z changes.
            pre_fallen = (
                float(pre_metrics["root_height"]) < success_args.fall_root_height
                or (float(pre_metrics["pelvis_up_z"]) < success_args.fall_upright_threshold
                    and float(pre_metrics["root_height"]) < success_args.fall_tilted_root_height)
            )
            if pre_fallen and not ever_fallen:
                ever_fallen, first_fall_time = True, float(data.time)

            dagger_row = None
            trace_row = {
                "timestamp": np.asarray(data.time, dtype=np.float64),
                "step": np.asarray(step, dtype=np.int64),
                "actions/z": z[0].cpu().numpy(),
                "actions/raw_action": action_to_execute[0].cpu().numpy(),
                "actions/current_action": current_action.astype(np.float32),
                "actions/unguarded_current_action": unguarded_action.astype(np.float32),
                "actions/q_target": q_target.astype(np.float32),
                "z_delta_l2": np.asarray(z_delta, dtype=np.float32),
                "z_changed": np.asarray(z_changed, dtype=np.uint8),
                "phase": np.asarray(active_phase.encode(), dtype="S128"),
                "mode": np.asarray(str(mode).encode(), dtype="S192"),
                "world/object_position": data.qpos[box_qpos:box_qpos + 3].astype(np.float32),
                "world/object_quaternion": data.qpos[box_qpos + 3:box_qpos + 7].astype(np.float32),
                "world/robot_position": data.xpos[base_body_id].astype(np.float32),
                "world/object_linear_velocity": object_lin.astype(np.float32),
                "world/goal_position": goal.astype(np.float32),
                "last_action": raw_obs["last_action"][0].cpu().numpy(),
                "history_actor": student_obs["history_actor"][0, 0].cpu().numpy(),
                "hidden_reset": np.asarray(step == 0, dtype=np.uint8),
                "state": student_obs["state"][0, 0].cpu().numpy(),
                "evaluation/pre_goal_distance": np.asarray(pre_metrics["goal_distance"], dtype=np.float32),
            }
            trace_row.update({"guard/" + key: np.asarray(value) for key, value in guard_diagnostics.items()})
            if teacher_raw is not None:
                trace_row.update({
                    "actions/teacher_raw_action": teacher_raw[0].cpu().numpy(),
                    "actions/teacher_current_action": teacher_current_action.astype(np.float32),
                    "actions/student_quiet_raw_action": np.zeros(ACTION_DIM, np.float32) if student_quiet_raw is None else student_quiet_raw.astype(np.float32),
                    "actions/teacher_quiet_raw_action": np.zeros(ACTION_DIM, np.float32) if teacher_quiet_raw is None else teacher_quiet_raw.astype(np.float32),
                    "guard/quiet_valid": np.asarray(student_quiet_raw is not None and teacher_quiet_raw is not None, dtype=np.uint8),
                    "physical_contact": physical.astype(np.float32),
                    "evaluation/pre_object_height": np.asarray(pre_metrics["object_height"], dtype=np.float32),
                    "evaluation/pre_root_height": np.asarray(pre_metrics["root_height"], dtype=np.float32),
                    "evaluation/pre_object_speed": np.asarray(pre_metrics["object_speed"], dtype=np.float32),
                })
            if dagger is not None:
                if prompt is None:
                    raise RuntimeError("TeacherQuery.query_with_prompt returned no DAgger prompt")
                row = {
                    "state": student_obs["state"][0, 0].cpu().numpy(),
                    "last_action": student_obs["last_action"][0, 0].cpu().numpy(),
                    "history_actor": student_obs["history_actor"][0, 0].cpu().numpy(),
                    "depth_mm": depth_mm,
                    "discontinuity": np.asarray(0, dtype=np.uint8),
                    "discontinuity_kind": np.asarray(0, dtype=np.uint8),
                    "terminated": np.asarray(0, dtype=np.uint8),
                    "truncated": np.asarray(step == steps - 1, dtype=np.uint8),
                    "actions/z": z[0].cpu().numpy(),
                    "actions/actor_prompt": prompt[0].cpu().numpy(),
                    "actions/raw_action": raw_action[0].cpu().numpy(),
                    "actions/student_raw_action": student_raw[0].cpu().numpy(),
                    "actions/current_action": current_action.astype(np.float32),
                    "actions/q_target": q_target.astype(np.float32),
                    "command": command_np,
                    "timestamp": np.asarray(data.time, dtype=np.float64),
                    "world/object_position": data.qpos[box_qpos:box_qpos + 3].astype(np.float32),
                    "world/object_quaternion": data.qpos[box_qpos + 3:box_qpos + 7].astype(np.float32),
                    "world/robot_position": data.xpos[base_body_id].astype(np.float32),
                    "world/robot_quaternion": data.xquat[base_body_id].astype(np.float32),
                    "world/robot_linear_velocity": base_lin.astype(np.float32),
                    "world/robot_angular_velocity": base_ang.astype(np.float32),
                    "world/object_linear_velocity": object_lin.astype(np.float32),
                    "world/object_angular_velocity": object_ang.astype(np.float32),
                    "world/goal_position": goal.astype(np.float32),
                    "evaluation/goal_distance": np.asarray(pre_metrics["goal_distance"], dtype=np.float32),
                    "evaluation/object_speed": np.asarray(pre_metrics["object_speed"], dtype=np.float32),
                    "evaluation/success_window": np.asarray(success.success, dtype=np.uint8),
                    "physical_contact": physical.astype(np.float32),
                }
                row.update({name: value for name, value in trace_row.items()
                            if name.startswith("guard/") or name.startswith("actions/teacher_")
                            or name == "actions/student_quiet_raw_action"})
                dagger_row = row

            previous_physics_time = float(data.time)
            physics_reset = False
            for _ in range(substeps):
                torque = np.clip(
                    kp * (q_target - data.qpos[qpos]) - kd * data.qvel[qvel], -effort, effort
                )
                data.ctrl[actuator_ids] = torque
                mujoco.mj_step(model, data)
                if (
                    not np.isfinite(data.time) or data.time <= previous_physics_time
                    or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
                ):
                    physics_reset = True
                    break
                previous_physics_time = float(data.time)

            steps_executed = step + 1
            if physics_reset:
                termination_reason = "physics_reset"
                success.success = False
                success._success_steps = 0
                if dagger_row is not None:
                    dagger_row["truncated"] = np.asarray(1, dtype=np.uint8)
                    dagger.append(dagger_row)
                if trace is not None:
                    trace_row["evaluation/success_window"] = np.asarray(0, dtype=np.uint8)
                    trace_row["evaluation/fallen"] = np.asarray(ever_fallen, dtype=np.uint8)
                    trace.append(trace_row)
                break

            post_physical = _physical_hand_contacts(model, data, box_geom_id=box_geom_id, hand_body_ids=hand_ids)
            post_hysteresis, _ = hysteresis.update(data)
            post_contact = post_physical if contact_source == "physical" else post_hysteresis
            last_metrics = metrics_now(post_contact)
            provider.update({} if nonprivileged_provider else last_metrics,
                            goal_height=0.0 if nonprivileged_provider else ground_height)
            previous_success = success.success
            ObjectStateRecorder.update_success(
                success, last_metrics, getattr(provider, "controller", None) or success_controller,
                goal_height=float(box_cfg.get("ground_center_height", 0.185)),
            )
            if previous_success and not success.success and first_success_lost_time is None:
                first_success_lost_time = float(data.time)
            post_fallen = (
                float(last_metrics["root_height"]) < success_args.fall_root_height
                or (float(last_metrics["pelvis_up_z"]) < success_args.fall_upright_threshold
                    and float(last_metrics["root_height"]) < success_args.fall_tilted_root_height)
            )
            if post_fallen and not ever_fallen:
                ever_fallen, first_fall_time = True, float(data.time)
            if success.success:
                ever_success = True
                if first_success_time is None:
                    first_success_time = float(data.time)
            if dagger_row is not None:
                dagger.append(dagger_row)
            if trace is not None:
                trace_row.update({
                    "evaluation/success_window": np.asarray(success.success, dtype=np.uint8),
                    "evaluation/success_hold_steps": np.asarray(success._success_steps, dtype=np.int32),
                    "evaluation/fallen": np.asarray(post_fallen, dtype=np.uint8),
                    "evaluation/post_goal_distance": np.asarray(last_metrics["goal_distance"], dtype=np.float32),
                    "evaluation/post_object_speed": np.asarray(last_metrics["object_speed"], dtype=np.float32),
                    "evaluation/post_object_position": data.qpos[box_qpos:box_qpos + 3].astype(np.float32),
                    "evaluation/post_robot_position": data.xpos[base_body_id].astype(np.float32),
                    "evaluation/root_height": np.asarray(last_metrics["root_height"], dtype=np.float32),
                })
                trace.append(trace_row)

    except Exception:
        if dagger is not None:
            dagger.close(bool(success.success), "exception", finalized=False)
        if trace is not None:
            trace.close(bool(success.success), "exception", finalized=False)
        raise
    finally:
        if renderer is not None:
            renderer.close()
    rollout_elapsed = time.perf_counter() - rollout_started

    if dagger is not None:
        dagger.close(bool(success.success), termination_reason, finalized=termination_reason != "physics_reset")
    if trace is not None:
        trace.close(bool(success.success), termination_reason, finalized=termination_reason != "physics_reset")
    elapsed = time.perf_counter() - run_started
    if args.task == "carry_box":
        success_definition = "ObjectStateRecorder.update_success strict height-banded 3D Carry terminal window"
        success_parameters = {
            "target_box_z": success_controller.target_box_z,
            "terminal_radius": success_controller.terminal_radius,
            "terminal_speed": success_controller.terminal_speed,
            "terminal_steps": success_controller.terminal_steps_required,
            "fall_root_height": success_args.fall_root_height,
            "fall_upright_threshold": success_args.fall_upright_threshold,
            "fall_tilted_root_height": success_args.fall_tilted_root_height,
        }
    else:
        success_definition = "ObjectStateRecorder.update_success push physical hold window"
        success_parameters = {
            key: getattr(success_args, key) for key in (
                "push_success_distance", "push_success_speed", "push_max_lift",
                "push_upright_min", "push_success_steps", "fall_root_height",
                "fall_upright_threshold", "fall_tilted_root_height",
            )
        }
    action_smoothness_rms = (
        float(np.sqrt(action_delta_sq_sum / action_delta_value_count))
        if action_delta_value_count else None
    )
    final_goal_distance = float(last_metrics.get("goal_distance", float("nan")))
    final_object_speed = float(last_metrics.get("object_speed", float("nan")))
    result = {
        "mode": args.mode,
        "initialization": initialization_mode,
        "initial_conditions_override": initial_conditions_override,
        "label": ("T0_original_controller_teacher" if args.z_provider == "teacher_oracle_dynamic" else "T1_fixed_reward_z_teacher") if args.mode == "teacher" else args.mode,
        "z_provider": provider.metadata,
        "student_visited_teacher_error": {
            name: {"frames": count // ACTION_DIM,
                   "rmse": float(np.sqrt(squared / count)) if count else None,
                   "mae": absolute / count if count else None}
            for name, (count, squared, absolute) in diagnostic_sums.items()
        },
        "first_persistent_action_error_time_seconds": first_persistent_action_error_time,
        "action_error_diagnostic_definition": "same-state same-z raw RMSE >0.1 for5 consecutive controls; not physical failure",
        "first_success_lost_time_seconds": first_success_lost_time,
        "kick_guard": {
            "enabled": kick_guard is not None,
            "quiet_z": provider.z_bank["get_up_stand"][0].cpu().tolist() if kick_guard is not None else None,
            "quiet_policy": args.mode if kick_guard is not None else None,
            "modified_steps": guard_modified_steps,
            "normalized_action_delta_rms": float(np.sqrt(guard_action_delta_sq / max(1, steps_executed * ACTION_DIM))),
            "student_quiet_queries_advance_hidden": False,
        },
        "z_change_threshold_l2": 1e-4,
        "z_change_count": len(z_change_steps),
        "z_change_steps": z_change_steps,
        "mode_change_steps": mode_change_steps,
        "z_probes": z_probe_rows,
        "z_intervention": {"start": getattr(args, "z_intervention_start", -1),
                           "steps": getattr(args, "z_intervention_steps", 0),
                           "latent_index": getattr(args, "z_intervention_index", 0)},
        "task": args.task,
        "episode_file": str(episode_path),
        "steps": steps_executed,
        "planned_steps": steps,
        "termination_reason": termination_reason,
        "success": bool(success.success),
        "ever_success": ever_success,
        "first_success_time_seconds": first_success_time,
        "ever_fallen": ever_fallen,
        "first_fall_time_seconds": first_fall_time,
        "success_definition": success_definition,
        "success_parameters": success_parameters,
        "success_hold_steps": int(success._success_steps),
        "goal_distance_m": final_goal_distance if np.isfinite(final_goal_distance) else None,
        "final_robot_position": data.xpos[base_body_id].tolist(),
        "final_object_position": data.qpos[box_qpos:box_qpos + 3].tolist(),
        "goal_position": goal.tolist(),
        "object_speed_mps": final_object_speed if np.isfinite(final_object_speed) else None,
        "action_smoothness_rms": action_smoothness_rms,
        "elapsed_seconds": elapsed,
        "rollout_elapsed_seconds": rollout_elapsed,
        "steps_per_second": steps_executed / rollout_elapsed if rollout_elapsed > 0 else 0.0,
        "command": command_np.tolist(),
        "command_source": command_source,
        "depth_capture": renderer is not None,
        "sidecar": None if dagger is None else str(dagger.path),
        "trace": None if trace is None else str(trace.path),
        "scene_parameters": scene,
        "physics_identity": physics_identity,
        "code_sha256": code_sha256,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "runtime_source_sha256": {
            name: _sha256(Path(__file__).parent / name)
            for name in ("model.py", "dataset.py", "rollout.py", "z_provider.py", "kick_guard.py", "teacher_query.py")
        },
        "latent_file": str(latent_path),
        "latent_sha256": latent_sha256,
        "checkpoint_sha256": checkpoint_hashes,
        "teacher_body_order": body_order_report,
        "initial_observation_max_abs_errors": initial_observation_errors,
        "initial_policy_max_abs_errors": initial_policy_errors,
        "teacher_fb_model_file": str(FB_MODEL_FILE),
        "teacher_fb_model_sha256": FB_MODEL_SHA256,
    }
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(_json_safe(result), ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"result_file": str(output), "mode": args.mode,
                          "steps": steps_executed, "success": bool(success.success),
                          "termination_reason": termination_reason}, ensure_ascii=False), flush=True)
    else:
        print(json.dumps(_json_safe(result), ensure_ascii=False, allow_nan=False), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("teacher", "student", "dagger"), required=True)
    parser.add_argument("--diagnose-teacher", action="store_true", help="Query same-state same-z Teacher labels without executing them")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--episode-file", type=Path, required=True)
    parser.add_argument("--initial-conditions", type=Path, help="Explicit seeded fresh reset parameters; source HDF is read-only and used as a scene template")
    parser.add_argument("--initialization", choices=("recorded_pose", "official_reset"),
                        help="Oracle controller defaults to the exact official reset; legacy controls keep recorded-pose reconstruction")
    parser.add_argument("--latent-file", type=Path)
    parser.add_argument("--z-provider", choices=("teacher_oracle_dynamic", "recorded_dynamic", "fixed_reward_z", "nonprivileged_dynamic"), default="fixed_reward_z")
    parser.add_argument("--kick-guard", choices=("match_task", "off"), default="match_task")
    parser.add_argument("--z-probes", action="store_true", help="Evaluate valid recorded z at identical current observation and hidden state")
    parser.add_argument("--z-intervention-start", type=int, default=-1)
    parser.add_argument("--z-intervention-steps", type=int, default=0)
    parser.add_argument("--z-intervention-index", type=int, default=0)
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--student-checkpoint", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    command_args = parser.add_mutually_exclusive_group()
    command_args.add_argument("--command", type=float, nargs=6, help="Policy-command override; simulator goal stays at the recorded destination")
    command_args.add_argument("--episode-goal-command", action="store_true")
    parser.add_argument("--seed", type=int, default=4728)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--goal-marker-radius", type=float, default=0.20)
    parser.add_argument("--render-size", type=int, default=720)
    args = parser.parse_args()
    if (args.mode in ("teacher", "dagger") or args.z_provider == "teacher_oracle_dynamic") and args.teacher_checkpoint is None:
        parser.error("--teacher-checkpoint is required for teacher and dagger modes")
    if args.mode in ("student", "dagger") and args.student_checkpoint is None:
        parser.error("--student-checkpoint is required for student and dagger modes")
    if args.mode == "dagger" and args.dataset_root is None:
        parser.error("--dataset-root is required for dagger mode")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    run(args)


if __name__ == "__main__":
    main()
