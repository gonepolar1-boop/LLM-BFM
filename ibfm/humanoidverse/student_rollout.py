"""Student execution inside the original MuJoCo tasks, and offline action evaluation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from .agents.buffers.object_state import ObjectStateRecorder
from .agents.buffers.student_dataset import StudentDataset
from .agents.student import StudentActor
from .utils.helpers import augment_depth, preprocess_depth



def load_behavior_schedule(path, device):
    """Read explicit canonical skills once; no state-based skill selector is added."""
    if path is None:
        return None, None
    path = Path(path)
    config = json.loads(path.read_text())
    segments = []
    previous_end = 0
    for entry in config["segments"]:
        end = int(entry["end_step"])
        if end <= previous_end:
            raise ValueError("Behavior schedule endpoints must be strictly increasing.")
        value = np.load(path.parent / entry["latent_file"]).astype(np.float32).reshape(1, 256)
        segments.append((end, torch.as_tensor(value, device=device), entry["name"]))
        previous_end = end
    if not segments:
        raise ValueError("Behavior schedule is empty.")
    return segments, config


def behavior_latent(schedule, step):
    for end, z, name in schedule:
        if step < end:
            return z, f"behavior_{name}"
    _, z, name = schedule[-1]
    return z, f"behavior_{name}"


class StudentPolicy:
    def __init__(self, checkpoint_path, device):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.action_target = checkpoint["training_config"]["action_target"]
        self.checkpoint_epoch = int(checkpoint["completed_epoch"])
        self.training_episodes = len(checkpoint["dataset_episode_paths"])
        if self.action_target not in ("raw_action", "current_action"):
            raise ValueError(f"Unknown checkpoint action target: {self.action_target}")
        if self.action_target != "raw_action" and os.environ.get("UFO_TEACHER_COMPARE", "0") == "1":
            raise ValueError("Online Teacher comparison supports raw_action checkpoints only.")
        self.device = torch.device(device)
        self.model = StudentActor.from_config(checkpoint["model_config"])
        self.model.load_state_dict(checkpoint["student_state_dict"], strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.trace = os.environ.get("UFO_EVALUATE", "0") == "1"
        self.z_trace, self.raw_trace = [], []
        self.current_trace, self.target_trace = [], []
        self.reset_steps = []
        self.sensor_perturbation = os.environ.get("UFO_SENSOR_PERTURBATION", "0") == "1"
        if self.sensor_perturbation:
            self.sensor_seed = int(os.environ["UFO_SENSOR_SEED"])
            self.sensor_generator = torch.Generator(device=self.device)
        self.reset()

    def reset(self):
        self.reset_steps.append(len(self.z_trace))
        self.hidden = None
        self.pre_step_hidden = None
        self.depth_history = []
        if self.sensor_perturbation:
            self.sensor_generator.manual_seed(self.sensor_seed)
            self.sensor_depth_delay = int(torch.randint(
                0, 3, (1,), device=self.device, generator=self.sensor_generator,
            ).item())

    def begin_step(self, depth_m):
        depth = torch.as_tensor(depth_m, device=self.device, dtype=torch.float32)[None, None]
        depth = preprocess_depth(depth)  # [1,1,36,64], same processing as S2
        if self.sensor_perturbation:
            self.depth_history.append(depth)
            self.depth_history = self.depth_history[-3:]
            depth = self.depth_history[max(0, len(self.depth_history) - 1 - self.sensor_depth_delay)]
            depth = augment_depth(depth, generator=self.sensor_generator)
        self.depth = depth
        self.pre_step_hidden = self.hidden

    @torch.no_grad()
    def act(self, observation, z, mean=True, *, advance=True):
        action, next_hidden = self.model(
            robot_state=observation["state"][..., :64].to(self.device),
            last_action=observation["last_action"].to(self.device),
            history_actor=observation["history_actor"].to(self.device),
            depth=self.depth,
            z=z.to(self.device),
            hidden=self.pre_step_hidden,
        )
        if advance:
            self.hidden = next_hidden
            if self.trace:
                self.z_trace.append(z.detach().cpu().numpy()[0].copy())
                self.raw_trace.append(action.cpu().numpy()[0].copy())
        return action

    def record_execution(self, current_action, q_target):
        if self.trace:
            self.current_trace.append(np.asarray(current_action).copy())
            self.target_trace.append(np.asarray(q_target).copy())

    def save_trace(self, path):
        if not self.trace:
            return
        z = np.asarray(self.z_trace, dtype=np.float32)
        switches = np.flatnonzero(np.linalg.norm(np.diff(z, axis=0), axis=-1) > 1e-5) + 1
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, z=z, raw_action=np.asarray(self.raw_trace),
            current_action=np.asarray(self.current_trace), q_target=np.asarray(self.target_trace),
            z_switch_steps=switches, action_target=self.action_target,
            z_provider="external_skill_schedule" if os.environ.get("UFO_BEHAVIOR_SCHEDULE") else "teacher_oracle_dynamic",
            reset_steps=np.asarray(self.reset_steps), executed_policy=os.environ.get("UFO_POLICY", "teacher"),
        )


class RolloutEvaluation:
    """Reuse the recorder's physical success predicate without creating HDF5 data."""

    def __init__(self, task, compare_actions=False, student_policy=None):
        self.task = task
        self.policy_mode = os.environ.get("UFO_POLICY", "teacher")
        self.compare_actions = compare_actions
        self.student_policy = student_policy
        self.success_state = SimpleNamespace(task=task, post_success_steps=0)
        ObjectStateRecorder.reset_success(self.success_state)
        self.ever_success = False
        self.fall = False
        self.completion_time = None
        self.first_fall_time = None
        self.goal_distance = None
        self.goal_distance_xy = None
        self.initial_state = None
        self.initial_state_sha256 = None
        self.initial_goal = None
        self.steps = 0
        self.error_squared = self.error_absolute = 0.0
        self.action_values = 0
        self.comparison_steps = 0
        self.unseen_squared = self.response_squared = 0.0
        self.unseen_values = self.response_values = 0
        self.unseen_z = None
        self.unseen_source = os.environ.get("UFO_EVALUATION_Z")
        self.z_evaluation_interval = int(os.environ.get("UFO_Z_EVALUATION_INTERVAL", "50"))
        self.unseen_min_distance = None
        if self.unseen_source:
            if student_policy is None or student_policy.action_target != "raw_action" or not compare_actions:
                raise ValueError("Unseen-Z evaluation requires Student raw-action Teacher comparison.")
            z = np.load(self.unseen_source).astype(np.float32).reshape(1, 256)
            with h5py.File(os.environ["UFO_TRAIN_Z_BANK"], "r") as bank_file:
                train_z = bank_file["z_bank"][:]
            self.unseen_min_distance = float(np.linalg.norm(train_z - z, axis=-1).min())
            if self.unseen_min_distance <= 1e-3:
                raise ValueError("Evaluation z already occurs among training conditions.")
            self.unseen_z = torch.from_numpy(z)

    def capture_initial(self, data, goal_position):
        self.initial_state = {}
        digest = hashlib.sha256()
        for name in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat"):
            value = np.asarray(getattr(data, name)).copy()
            self.initial_state[name] = value.tolist()
            digest.update(name.encode())
            digest.update(value.tobytes())
        self.initial_state["time"] = float(data.time)
        self.initial_state_sha256 = digest.hexdigest()
        self.initial_goal = np.asarray(goal_position).tolist()

    def compare(self, student_raw, teacher_raw, *, observation=None, z=None, teacher=None):
        def array(value):
            return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)

        student_raw = array(student_raw).astype(np.float64)
        teacher_raw = array(teacher_raw).astype(np.float64)
        error = student_raw - teacher_raw
        self.error_squared += float(np.square(error).sum())
        self.error_absolute += float(np.abs(error).sum())
        self.action_values += error.size
        self.comparison_steps += 1
        if self.unseen_z is not None and self.comparison_steps % self.z_evaluation_interval == 0:
            alternate = self.unseen_z.to(z.device)
            with torch.no_grad():
                student_alternate = array(self.student_policy.act(observation, alternate, advance=False))
                teacher_alternate = array(teacher.act(observation, alternate, mean=True))
            unseen_error = student_alternate - teacher_alternate
            self.unseen_squared += float(np.square(unseen_error).sum())
            self.unseen_values += unseen_error.size
            if torch.linalg.vector_norm(alternate - z).item() > 1e-3:
                response_error = (student_alternate - student_raw) - (teacher_alternate - teacher_raw)
                self.response_squared += float(np.square(response_error).sum())
                self.response_values += response_error.size

    def update(self, metrics, controller, *, goal_height, time_s, step):
        ObjectStateRecorder.update_success(self.success_state, metrics, controller, goal_height=goal_height)
        if self.success_state.success and not self.ever_success:
            self.completion_time = float(time_s)
        self.ever_success |= self.success_state.success
        args = controller.args
        fallen = float(metrics["root_height"]) < args.fall_root_height or (
            float(metrics["pelvis_up_z"]) < args.fall_upright_threshold
            and float(metrics["root_height"]) < args.fall_tilted_root_height
        )
        if fallen and not self.fall:
            self.first_fall_time = float(time_s)
        self.fall |= fallen
        self.goal_distance_xy = float(metrics["goal_distance"])
        self.goal_distance = self.goal_distance_xy
        if self.task == "carry_box":
            target_height = getattr(controller, "target_box_z", goal_height)
            self.goal_distance = float(np.hypot(
                self.goal_distance_xy, float(metrics["object_height"]) - target_height
            ))
        self.steps = int(step)

    def video_label(self, base, controller, step):
        policy = self.policy_mode
        return (
            f"{base} | {policy} | phase={controller.phase} | step={step} "
            f"| success={int(self.success_state.success)}"
        )

    def save(self, path, termination_reason):
        mse = self.error_squared / self.action_values if self.action_values else None
        summary = {
            "task": self.task,
            "policy": self.policy_mode,
             "z_provider": "external_skill_schedule" if os.environ.get("UFO_BEHAVIOR_SCHEDULE") else "teacher_oracle_dynamic",
            "upper_controller_is_privileged": True,
            "guard_is_original_oracle": self.task == "kick_box" and (
                self.student_policy is None or self.student_policy.action_target == "raw_action"
            ),
            "task_success": bool(self.success_state.success),
            "ever_success": bool(self.ever_success),
            "fall": bool(self.fall),
            "completion_time": self.completion_time,
            "first_fall_time": self.first_fall_time,
            "final_object_goal_distance": self.goal_distance,
            "final_goal_distance_xy": self.goal_distance_xy,
            "distance_definition": "3d" if self.task == "carry_box" else "xy",
            "success_definition": "ObjectStateRecorder.update_success",
            "initial_state": self.initial_state,
            "initial_state_sha256": self.initial_state_sha256,
            "initial_goal": self.initial_goal,
            "num_steps": self.steps,
            "termination_reason": termination_reason,
            "action_mse": mse,
            "action_rmse": mse ** 0.5 if mse is not None else None,
            "action_mae": self.error_absolute / self.action_values if self.action_values else None,
            "action_comparison_values": self.action_values,
            "sensor_perturbation": bool(self.student_policy and self.student_policy.sensor_perturbation),
            "unseen_z_source": self.unseen_source,
            "unseen_z_min_distance_to_training": self.unseen_min_distance,
            "unseen_z_action_mse": self.unseen_squared / self.unseen_values if self.unseen_values else None,
            "z_response_mse": self.response_squared / self.response_values if self.response_values else None,
            "z_response_action_values": self.response_values,
        }
        if self.student_policy:
            summary["student_checkpoint"] = self.student_policy.checkpoint_path
            summary["action_target"] = self.student_policy.action_target
            summary["checkpoint_epoch"] = self.student_policy.checkpoint_epoch
            summary["training_episodes"] = self.student_policy.training_episodes
            z = np.asarray(self.student_policy.z_trace)
            summary["z_switch_count"] = int(np.count_nonzero(
                np.linalg.norm(np.diff(z, axis=0), axis=-1) > 1e-5
            )) if len(z) > 1 else 0
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2) + "\n")
        return summary


@torch.no_grad()
def offline_evaluate(checkpoint_path, dataset_roots, device, sequence_length, output):
    policy = StudentPolicy(checkpoint_path, device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    dataset = StudentDataset(dataset_roots)
    train_paths = {str(Path(path).resolve()) for path in checkpoint["dataset_episode_paths"]}
    totals = {}
    for index, path in enumerate(dataset.episode_paths):
        episode = dataset[index]
        task = path.parent.name
        stats = totals.setdefault(task, {"squared": 0.0, "absolute": 0.0, "values": 0, "episodes": 0})
        hidden = None
        for start in range(0, len(episode["z"]), sequence_length):
            inputs = {
                key: episode[key][None, start:start + sequence_length].to(policy.device)
                for key in ("robot_state", "last_action", "history_actor", "depth", "z")
            }
            prediction, hidden = policy.model(**inputs, hidden=hidden)
            target = episode[policy.action_target][None, start:start + sequence_length].to(policy.device)
            if policy.action_target == "current_action":
                target = target / 5.0
            error = (prediction - target).double()
            stats["squared"] += error.square().sum().item()
            stats["absolute"] += error.abs().sum().item()
            stats["values"] += error.numel()
        stats["episodes"] += 1
    totals["overall"] = {
        key: sum(stats[key] for stats in totals.values())
        for key in ("squared", "absolute", "values", "episodes")
    }
    metrics = {
        task: {
            "mse": stats["squared"] / stats["values"],
            "rmse": (stats["squared"] / stats["values"]) ** 0.5,
            "mae": stats["absolute"] / stats["values"],
            "episodes": stats["episodes"],
            "frames": stats["values"] // policy.model.action_dim,
        }
        for task, stats in totals.items()
    }
    overlap = sum(str(path) in train_paths for path in dataset.episode_paths)
    result = {
        "checkpoint": policy.checkpoint_path,
        "action_target": policy.action_target,
        "training_episode_overlap": overlap,
        "evaluation_scope": "training-set fitting evaluation" if overlap else "explicit evaluation dataset",
        "metrics": metrics,
    }
    print(json.dumps(result, indent=2), flush=True)
    if output:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-roots", nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--output")
    args = parser.parse_args()
    offline_evaluate(args.checkpoint, args.dataset_roots, args.device, args.sequence_length, args.output)
