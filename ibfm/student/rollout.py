"""Run T1 fixed-reward-z Teacher, Student, or DAgger in the recorded MuJoCo scene.

Starts at the schema-3 episode's first recorded robot/object pose (qpos offsets
are relative to the RobotSpec defaults), then runs a fresh 50 Hz / 5 ms CPU
MuJoCo loop. The task launchers' FSM action path is intentionally bypassed:
it selects privileged phase latents and guards, while T1/Student must use one
fixed z for the full episode. Scene construction, observation, camera, contact,
RobotSpec, and PD helpers are imported from the existing implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import random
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
        candidate = REPO.joinpath(*parts[parts.index("ibfm"):])
        if candidate.is_file():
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
            "actions/z": "one fixed reward latent for the episode",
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
    latent_path = args.latent_file.expanduser().resolve()
    code_sha256 = _sha256(Path(__file__).resolve())
    latent_sha256 = _sha256(latent_path)
    z = _load_reward_z(latent_path).to(device)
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
    if args.mode in ("teacher", "dagger"):
        teacher = TeacherQuery.from_checkpoint(
            args.teacher_checkpoint, task=args.task, device=device, load_mode="actor_only"
        )
    if args.mode in ("student", "dagger"):
        student = StudentActor.from_checkpoint(args.student_checkpoint, device=device).eval()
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

    helpers = _load_scene_helpers()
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
    privileged_body_names: list[str] = []
    body_order_report: dict[str, Any] | None = None
    if teacher is not None:
        motion_cache = scene.get("motion_cache")
        if motion_cache is None:
            raise ValueError("Teacher/DAgger requires schema-3 scene_parameters_json.motion_cache")
        recorded_motion = Path(motion_cache)
        if not recorded_motion.is_absolute():
            # Relative metadata belongs to the recorded project, not this checkout's LFS pointers.
            recorded_project = next(parent for parent in Path(scene["robot_xml"]).parents if parent.name == "ibfm")
            recorded_motion = recorded_project / recorded_motion
        motion_path = _relocate_recorded_path(recorded_motion, "motion_cache")
        motion_key, motion = _load_motion(motion_path, int(scene.get("motion_id", 0)))
        privileged_body_names = [str(name) for name in motion["body_names"]]
        del motion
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
    renderer = (
        mujoco.Renderer(model, height=int(D435I_CONFIG.height), width=int(D435I_CONFIG.width))
        if student is not None else None
    )
    camera_option = mujoco.MjvOption()
    camera_option.geomgroup[:] = 0
    camera_option.geomgroup[list(D435I_CONFIG.enabled_geom_groups)] = 1
    camera_option.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = bool(D435I_CONFIG.use_textures)

    current_action = first["last_action"].copy()
    substeps = round(CONTROL_DT / SIM_DT)
    steps = int(args.steps if args.steps is not None else record["length"])
    hidden = None
    last_metrics: dict[str, Any] = {}
    initial_observation_errors: dict[str, float] = {}
    steps_executed = 0
    termination_reason = "max_steps" if args.steps is not None else "source_horizon"
    ever_fallen = False
    first_fall_time: float | None = None
    ever_success = False
    first_success_time: float | None = None
    action_delta_sq_sum = 0.0
    action_delta_value_count = 0
    previous_action = current_action.copy()
    rollout_started = time.perf_counter()
    try:
        if args.mode == "dagger":
            dagger = DaggerSidecar(
                args.dataset_root.expanduser().resolve(), args.task, episode_path,
                {"role": "T1-fixed-reward-z-student_dagger_v1", "task": args.task,
                 "seed": args.seed, "command": command_np.tolist(), "command_source": command_source,
                 "source_episode": str(episode_path), "latent_file": str(latent_path),
                 "latent_sha256": latent_sha256, "code_sha256": code_sha256,
                 "checkpoint_sha256": checkpoint_hashes,
                 "teacher_body_order": body_order_report,
                 "teacher_fb_model_file": str(FB_MODEL_FILE),
                 "teacher_fb_model_sha256": FB_MODEL_SHA256},
            )
        for step in range(steps):
            dof_pos, dof_vel = data.qpos[qpos].copy(), data.qvel[qvel].copy()
            base_lin, base_ang = _world_body_velocity(model, data, base_body_id)
            object_lin, object_ang = _world_body_velocity(model, data, box_body_id)
            physical = _physical_hand_contacts(model, data, box_geom_id=box_geom_id, hand_body_ids=hand_ids)
            approximate, _ = hysteresis.update(data)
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
            teacher_obs = dict(raw_obs)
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
                "state": raw_obs["state"][:, :STATE_DIM].unsqueeze(1),
                "last_action": raw_obs["last_action"].unsqueeze(1),
                "history_actor": raw_obs["history_actor"].unsqueeze(1),
                "depth": depth,
            }

            prompt = None
            student_raw = None
            if args.mode == "teacher":
                raw_action = teacher.query(teacher_obs, z)
                action_to_execute = raw_action
            elif args.mode == "student":
                raw_action, hidden = _student_step(student, student_obs, z, command, hidden)
                action_to_execute = raw_action
            else:
                student_raw, hidden = _student_step(student, student_obs, z, command, hidden)
                teacher_result = teacher.query_with_prompt(teacher_obs, z)
                raw_action, prompt = teacher_result["action"], teacher_result["prompt"]
                raw_action = raw_action.reshape(1, ACTION_DIM)
                action_to_execute = student_raw

            action = action_to_execute.reshape(1, ACTION_DIM)[0].detach().cpu().numpy()
            current_action = np.clip(action * float(training.normalize_action_to), -action_clip, action_clip)
            action_delta = current_action - previous_action
            action_delta_sq_sum += float(np.square(action_delta).sum())
            action_delta_value_count += int(action_delta.size)
            previous_action = current_action.copy()
            q_target = np.clip(defaults + current_action * target_scale, limits[:, 0], limits[:, 1])
            # Same official normalization, target scaling, joint limits and PD;
            # no controller latent selection, guard or phase-conditioned repair.
            pre_metrics = helpers._controller_metrics(
                model, data, base_body_id=base_body_id, box_body_id=box_body_id,
                box_qpos_address=box_qpos, contact=contact, goal=goal,
                ground_height=float(box_cfg.get("ground_center_height", 0.185)),
                lift_height=float(box_cfg.get("lift_height", 0.35)),
                push_standoff_distance=float(scene.get("push_standoff_distance", 0.55)),
            )
            pre_fallen = (
                float(pre_metrics["root_height"]) < success_args.fall_root_height
                or (float(pre_metrics["pelvis_up_z"]) < success_args.fall_upright_threshold
                    and float(pre_metrics["root_height"]) < success_args.fall_tilted_root_height)
            )
            if pre_fallen and not ever_fallen:
                ever_fallen, first_fall_time = True, float(data.time)

            dagger_row = None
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
                }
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
                break

            post_physical = _physical_hand_contacts(model, data, box_geom_id=box_geom_id, hand_body_ids=hand_ids)
            post_hysteresis, _ = hysteresis.update(data)
            post_contact = post_physical if contact_source == "physical" else post_hysteresis
            last_metrics = helpers._controller_metrics(
                model, data, base_body_id=base_body_id, box_body_id=box_body_id,
                box_qpos_address=box_qpos, contact=post_contact, goal=goal,
                ground_height=float(box_cfg.get("ground_center_height", 0.185)),
                lift_height=float(box_cfg.get("lift_height", 0.35)),
                push_standoff_distance=float(scene.get("push_standoff_distance", 0.55)),
            )
            ObjectStateRecorder.update_success(
                success, last_metrics, success_controller,
                goal_height=float(box_cfg.get("ground_center_height", 0.185)),
            )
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

    except Exception:
        if dagger is not None:
            dagger.close(bool(success.success), "exception", finalized=False)
        raise
    finally:
        if renderer is not None:
            renderer.close()
    rollout_elapsed = time.perf_counter() - rollout_started

    if dagger is not None:
        dagger.close(bool(success.success), termination_reason, finalized=True)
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
        "label": "T1_fixed_reward_z_teacher" if args.mode == "teacher" else args.mode,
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
        "depth_capture": student is not None,
        "sidecar": None if dagger is None else str(dagger.path),
        "scene_parameters": scene,
        "code_sha256": code_sha256,
        "latent_file": str(latent_path),
        "latent_sha256": latent_sha256,
        "checkpoint_sha256": checkpoint_hashes,
        "teacher_body_order": body_order_report,
        "initial_observation_max_abs_errors": initial_observation_errors,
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
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--episode-file", type=Path, required=True)
    parser.add_argument("--latent-file", type=Path, required=True)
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
    if args.mode in ("teacher", "dagger") and args.teacher_checkpoint is None:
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
