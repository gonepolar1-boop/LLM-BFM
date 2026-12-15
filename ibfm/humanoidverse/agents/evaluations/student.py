"""Run a trained Student inside the original task loops and record paired metrics."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from ..buffers.object_state import depth_to_mm, physical_task_success
from ..student import StudentActor
from ...utils.helpers import preprocess_depth
from ...carry_goal_sim2sim import CONTROL_DT


class StudentEvaluation:
    """Optional S4 recorder; the original controller remains the dynamic-z oracle.

    Only act() calls Student, once per control step. Task metrics, phase and
    mode are evaluation labels, never Student inputs. Kick's original Teacher
    guard remains outside this class and is recorded as privileged assistance.
    """

    def __init__(self, task, output_dir, *, checkpoint=None, device="cuda", max_steps=3000):
        if max_steps <= 0:
            raise ValueError("Student evaluation requires a positive max_steps.")
        self.task = task
        self.output_dir = Path(output_dir)
        if any((self.output_dir / name).exists() for name in ("evaluation.json", "actions.npz")):
            raise FileExistsError(f"Evaluation already exists: {self.output_dir}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint = str(Path(checkpoint).resolve()) if checkpoint else None
        self.device = torch.device(device)
        self.student = StudentActor.from_checkpoint(self.checkpoint, device=device) if checkpoint else None
        self.dagger_metadata = {}
        if os.environ.get("UFO_DAGGER_CAPTURE") == "1":
            if self.student is None or os.environ.get("UFO_COLLECT_OBJECT_STATE") != "1":
                raise ValueError("DAgger requires a Student checkpoint and HDF5 recording.")
            alpha = float(os.environ["UFO_DAGGER_ALPHA"])
            if not 0.0 <= alpha <= 1.0:
                raise ValueError("Expected a Student action weight in [0, 1].")
            mode = os.environ.get("UFO_DAGGER_ACTION_MODE", "probability")
            if mode not in ("probability", "blend"):
                raise ValueError(f"Unknown DAgger action mode: {mode}")
            seed = int(os.environ["UFO_DAGGER_ACTION_SEED"])
            self.action_rng = np.random.default_rng(seed)
            self.dagger_metadata = {
                "dagger_capture": 1, "dagger_method": os.environ.get("UFO_DAGGER_METHOD", "exp01"),
                "dagger_action_mode": mode, "dagger_alpha": alpha,
                "dagger_action_seed": seed,
                "dagger_global_episode_index": int(os.environ["UFO_DAGGER_GLOBAL_EPISODE_INDEX"]),
                "dagger_episode_seed": int(os.environ["SCENE_SEED"]),
                "dagger_batch": int(os.environ["UFO_DAGGER_BATCH"]),
                "student_checkpoint_path": self.checkpoint,
                "policy_version": os.environ["UFO_DAGGER_POLICY_VERSION"],
            }
        self.still_steps = 0
        self.stalled_fall = False
        self.max_steps = max_steps
        self.hidden = None
        self.samples = []
        self.pending = {}
        self.previous_z = None
        self.z_change_times = []
        self.reset_steps = []
        self.success_steps = 0
        self.success = self.ever_success = self.ever_fallen = False
        self.was_fallen = False
        self.fall_count = 0
        self.first_fall_time = None
        self.post_success_steps = 0
        self.last_goal_distance = None
        self.action_scale = None
        self.initial_state = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close(error=str(exc_value) if exc_type is not None else None)
        return False

    def initialize(self, qpos, qvel, goal, kp, kd, defaults, target_scale):
        # Metadata only: never passed to Student or used to choose its actions.
        self.initial_state = {
            name: np.asarray(value).tolist()
            for name, value in (
                ("qpos", qpos), ("qvel", qvel), ("goal", goal), ("kp", kp),
                ("kd", kd), ("defaults", defaults), ("target_scale", target_scale),
            )
        }

    def reset(self):
        self.hidden = None
        self.previous_z = None
        self.success_steps = 0
        self.success = self.was_fallen = False
        self.post_success_steps = 0
        self.still_steps = 0
        self.stalled_fall = False
        self.reset_steps.append(len(self.samples))

    @torch.inference_mode()
    def act(self, observation, z, depth_m, teacher_raw_action):
        teacher_raw_action = np.asarray(teacher_raw_action, dtype=np.float32)
        latent = z.detach().cpu().numpy()[0].copy()
        if self.previous_z is not None and not np.allclose(latent, self.previous_z, rtol=0, atol=1e-6):
            self.z_change_times.append(len(self.samples) * CONTROL_DT)
        self.previous_z = latent
        raw_action = teacher_raw_action.copy()
        if self.student is not None:
            student_obs = {
                "state": observation["state"][:, :64].to(self.device),
                "last_action": observation["last_action"].to(self.device),
                "history_actor": observation["history_actor"].to(self.device),
                "depth": preprocess_depth(
                    torch.as_tensor(depth_to_mm(depth_m).astype(np.float32) / 1000.0,
                                    device=self.device)[None, None]
                ),
            }
            action, self.hidden = self.student(student_obs, z.to(self.device), hidden=self.hidden)
            raw_action = action[0].cpu().numpy()
        if not np.isfinite(raw_action).all() or not np.isfinite(teacher_raw_action).all():
            raise RuntimeError("Actor returned a non-finite action.")

        # Advance Student memory on every step. Only the executed action is mixed,
        # before scaling and guards. The label stays Teacher at this state and z.
        executed = raw_action
        self.recorded_actions = {"raw_action": raw_action.copy()}
        if self.dagger_metadata:
            alpha = self.dagger_metadata["dagger_alpha"]
            if self.dagger_metadata["dagger_action_mode"] == "blend":
                executed = alpha * raw_action + (1.0 - alpha) * teacher_raw_action
            elif self.action_rng.random() >= alpha:
                executed = teacher_raw_action
            self.recorded_actions = {
                "raw_action": teacher_raw_action.copy(),
                "student_raw_action": raw_action.copy(),
                "executed_raw_action": executed.copy(),
            }
        self.pending = {"z": latent, "teacher_raw_action": teacher_raw_action.copy(), **self.recorded_actions}
        return executed

    def update(self, metrics, controller, *, goal_height, phase, mode, current_action, q_target, action_scale, qvel):
        ready, required_steps, fallen = physical_task_success(
            self.task, metrics, controller, goal_height=goal_height
        )
        if self.dagger_metadata.get("dagger_method") == "fine":
            # Keep get-up attempts. Only truncate a motionless fall after five seconds.
            still = fallen and np.max(np.abs(qvel)) < 0.1
            self.still_steps = self.still_steps + 1 if still else 0
            self.stalled_fall = self.still_steps * CONTROL_DT >= 5.0
        self.success_steps = self.success_steps + 1 if ready and not fallen else 0
        self.success = self.success_steps >= required_steps
        self.ever_success |= self.success
        self.post_success_steps = max(0, self.success_steps - required_steps)
        time_s = (len(self.samples) + 1) * CONTROL_DT
        if fallen and not self.was_fallen:
            self.fall_count += 1
            if self.first_fall_time is None:
                self.first_fall_time = time_s
        self.was_fallen = fallen
        self.ever_fallen |= fallen
        self.action_scale = float(action_scale)
        self.last_goal_distance = float(metrics["goal_distance"])
        self.samples.append({
            **self.pending,
            "current_action": np.asarray(current_action, dtype=np.float32).copy(),
            "q_target": np.asarray(q_target, dtype=np.float32).copy(),
            "time_s": time_s,
            "phase": str(phase),
            "mode": str(mode),
            "goal_distance_m": self.last_goal_distance,
            "object_height_m": float(metrics["object_height"]),
            "root_height_m": float(metrics["root_height"]),
            "success_window_steps": self.success_steps,
            "success": self.success,
            "fallen": fallen,
        })

    def close(self, *, error=None):
        steps = len(self.samples)
        # Only collection can stop early. Paired evaluation always runs to max_steps.
        task_complete = bool(self.dagger_metadata) and self.post_success_steps >= int(os.environ["UFO_POST_SUCCESS_STEPS"])
        completed = error is None and (steps == self.max_steps or task_complete or self.stalled_fall) and not self.reset_steps
        reason = "task_complete" if task_complete else "max_steps"
        if self.stalled_fall:
            reason = "stalled_fall"
        if not completed:
            reason = "exception" if error is not None else "manual_exit_or_reset"
        summary = {
            "task": self.task,
            "arm": "student" if self.student is not None else "teacher",
            "student_checkpoint": self.checkpoint,
            "z_provider": "teacher_oracle_dynamic",
            "privileged_boundary": (
                "Original Teacher controller uses privileged state to choose z; "
                "original Kick guard may also use Teacher actions and privileged state. "
                "Student Actor receives only depth, robot state, last action, history and canonical z."
            ),
            "finalized": completed,
            "num_steps": steps,
            "max_steps": self.max_steps,
            "termination_reason": reason,
            **self.dagger_metadata,
            "error": error,
            "final_success": bool(self.success),
            "ever_success": bool(self.ever_success),
            "fallen": bool(self.ever_fallen),
            "fall_count": self.fall_count,
            "first_fall_time_s": self.first_fall_time,
            "final_goal_distance_m": self.last_goal_distance,
            "z_change_count": len(self.z_change_times),
            "z_change_times_s": self.z_change_times,
            "physical_reset_steps": self.reset_steps,
            "action_scale": self.action_scale,
            "control_dt": CONTROL_DT,
            "initial_state": self.initial_state,
        }
        if self.samples:
            arrays = {key: np.asarray([sample[key] for sample in self.samples]) for key in self.samples[0]}
            edges = np.diff(arrays["success"].astype(np.int8), prepend=0, append=0)
            holds = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
            summary["longest_success_s"] = float(holds.max(initial=0) * CONTROL_DT)
            # This Teacher label uses the Student-visited state and the identical z.
            predicted = arrays["student_raw_action"] if self.dagger_metadata else arrays["raw_action"]
            executed = arrays["executed_raw_action"] if self.dagger_metadata else arrays["raw_action"]
            summary["raw_action_rmse"] = float(np.sqrt(np.mean(
                (predicted - arrays["teacher_raw_action"]) ** 2
            )))
            summary["execution_adjustment_rmse"] = float(np.sqrt(np.mean(
                (arrays["current_action"] / self.action_scale - executed) ** 2
            )))
            np.savez_compressed(self.output_dir / "actions.npz", **arrays)
        temporary = self.output_dir / "evaluation.tmp"
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(self.output_dir / "evaluation.json")
        print(f"[student-eval] {self.task}: final_success={self.success} "
              f"ever_success={self.ever_success} fallen={self.ever_fallen} "
              f"steps={steps} finalized={completed}", flush=True)
