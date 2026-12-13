"""Frozen BFM-Zero action projection and paired formal-task evaluation."""

import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open

from humanoidverse.agents.buffers.object_state import ObjectStateRecorder
from humanoidverse.agents.envs.utils.gym_spaces import json_to_space
from humanoidverse.agents.fb.model import FBModel
from humanoidverse.agents.fb_cpr_aux.model import FBcprAuxModelConfig

ROOT = Path(__file__).resolve().parents[1]


def digest(modules):
    result = hashlib.sha256()
    for module in modules:
        for name, tensor in module.state_dict().items():
            result.update(name.encode())
            result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def load_components(model_dir, device):
    config = FBcprAuxModelConfig(**json.loads((model_dir / "config.json").read_text()))
    if config.sphere_log_mode != "off":
        raise ValueError("This experiment requires the original BFM-Zero checkpoint without LOGO")
    kwargs = json.loads((model_dir / "init_kwargs.json").read_text())
    space = json_to_space(kwargs["obs_space"])
    modules = (
        config.archi.actor.build(space, config.archi.z_dim, kwargs["action_dim"]),
        config.archi.b.build(space, config.archi.z_dim),
        config.obs_normalizer.build(space),
    )
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        for module, prefix in zip(modules, ("_actor.", "_backward_map.", "_obs_normalizer.")):
            module.load_state_dict({
                key.removeprefix(prefix): checkpoint.get_tensor(key)
                for key in checkpoint.keys() if key.startswith(prefix)
            }, strict=True)
            module.eval().requires_grad_(False).to(device)
    return config, modules


class ProjectionEvaluation:
    """Use the recorder's exact physical success window without creating an HDF5 writer."""

    update_success = ObjectStateRecorder.update_success
    post_success_complete = ObjectStateRecorder.post_success_complete

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            self.close("manual_exit" if issubclass(exc_type, KeyboardInterrupt) else "exception")
        return False

    @classmethod
    def from_environment(cls, task, robot_training, defaults, target_scale, limits, model, data, controller, goal):
        output = os.environ.get("UFO_BFM0_EVAL_DIR")
        if output is None:
            return None
        return cls(Path(output), task, robot_training, defaults, target_scale, limits, model, data, controller, goal)

    def __init__(self, output, task, robot_training, defaults, target_scale, limits, model, data, controller, goal):
        self.output = output
        output.mkdir(parents=True, exist_ok=False)
        self.task = task
        self.project_enabled = os.environ.get("UFO_BFM0_PROJECT", "0") == "1"
        self.model, self.data = model, data
        self.defaults = np.asarray(defaults).copy()
        self.target_scale = np.asarray(target_scale).copy()
        self.limits = np.asarray(limits).copy()
        self.normalize = float(robot_training.normalize_action_to)
        self.action_clip = float(robot_training.action_clip_value)
        self.initial_qpos, self.initial_qvel = data.qpos.copy(), data.qvel.copy()
        self.initial_mocap_pos, self.initial_mocap_quat = data.mocap_pos.copy(), data.mocap_quat.copy()
        self.goal = np.asarray(goal).copy()
        self.control = robot_training.to_env_dict()
        physics = hashlib.sha256()
        for name in ("body_mass", "body_inertia", "body_pos", "body_quat", "dof_armature", "dof_damping",
                     "dof_frictionloss", "geom_size", "geom_pos", "geom_quat", "geom_friction", "geom_condim",
                     "geom_contype", "geom_conaffinity", "jnt_axis", "jnt_range", "actuator_gear"):
            physics.update(name.encode())
            physics.update(np.asarray(getattr(model, name)).tobytes())
        physics.update(np.asarray(model.opt.gravity).tobytes())
        physics.update(np.asarray([model.opt.timestep, model.opt.integrator, model.opt.solver,
                                   model.opt.iterations, model.opt.tolerance]).tobytes())
        physics.update(np.asarray(model.mesh_vert).tobytes())
        physics.update(np.asarray(model.mesh_face).tobytes())
        physics.update(self.defaults.tobytes())
        physics.update(self.target_scale.tobytes())
        physics.update(json.dumps({key: self.control[key] for key in ("stiffness", "damping", "effort_limits")}, sort_keys=True).encode())
        self.physics_sha256 = physics.hexdigest()
        self.started = time.perf_counter()
        self.steps = 0
        self.success = self.ever_success = self.fell = False
        self._success_steps = self._success_required_steps = self._post_success_steps = 0
        self.post_success_steps = 100
        self.last_metrics = {}
        self.closed = False
        self.rows, self.latents, self.raw_actions, self.q_targets, self.teacher_targets = [], [], [], [], []
        self.z = None
        if self.project_enabled:
            self.device = os.environ.get("UFO_BFM0_DEVICE", "cuda")
            self.memory_fraction = float(os.environ.get("UFO_BFM0_MEMORY_FRACTION", "0.08"))
            if self.device.startswith("cuda"):
                torch.cuda.set_per_process_memory_fraction(self.memory_fraction, torch.cuda.current_device())
            torch.set_float32_matmul_precision("highest")
            self.fit_steps = int(os.environ.get("UFO_BFM0_FIT_STEPS", "96"))
            self.dls_steps = int(os.environ.get("UFO_BFM0_DLS_STEPS", "6"))
            self.tolerance = float(os.environ.get("UFO_BFM0_FIT_MSE", "1e-5"))
            self.duty_cycle = float(os.environ.get("UFO_BFM0_DUTY_CYCLE", "0.1"))
            self.model_dir = Path(os.environ["UFO_BFM0_MODEL_DIR"])
            with torch.inference_mode(False):
                self.config, self.modules = load_components(self.model_dir, self.device)
                self.actor, self.backward, self.normalizer = self.modules
                self.defaults_t = torch.tensor(self.defaults, device=self.device, dtype=torch.float32)
                self.target_scale_t = torch.tensor(self.target_scale, device=self.device, dtype=torch.float32)
                self.scale_t = self.target_scale_t * self.normalize
                self.limits_t = torch.tensor(self.limits, device=self.device, dtype=torch.float32)
            self.holder = SimpleNamespace(cfg=self.config)
            self.frozen_before = digest(self.modules)
            self.generator = torch.Generator(device=self.device).manual_seed(int(os.environ.get("UFO_BFM0_SEED", "4728")))

    def _pause(self, started):
        if self.device.startswith("cuda") and self.duty_cycle < 1:
            torch.cuda.synchronize()
            delay = (time.perf_counter() - started) * (1 / self.duty_cycle - 1)
            time.sleep(delay)
            self.pause_seconds += delay

    def _project_z(self, z):
        return FBModel.project_z(self.holder, z)

    def project(self, observation, teacher_final_q_target):
        started = time.perf_counter()
        self.pause_seconds = 0.0
        with torch.inference_mode(False), torch.enable_grad():
            with torch.no_grad():
                obs = {
                    "state": observation["state"][..., :64].to(self.device).float().clone(),
                    "privileged_state": observation["privileged_state"][..., :463].to(self.device).float().clone(),
                    "last_action": observation["last_action"].to(self.device).float().clone(),
                    "history_actor": observation["history_actor"].to(self.device).float().clone(),
                }
                normalized = self.normalizer(obs)
                backward_z = self._project_z(self.backward(normalized))
                target = torch.tensor(teacher_final_q_target, device=self.device, dtype=torch.float32)[None]

            def raw_action(z):
                current_obs = {key: value.expand(z.shape[0], -1) for key, value in normalized.items()}
                return self.actor(current_obs, self._project_z(z), self.config.actor_std).mean

            def physical_q(raw):
                action = (raw * self.normalize).clamp(-self.action_clip, self.action_clip)
                return (self.defaults_t + action * self.target_scale_t).clamp(self.limits_t[:, 0], self.limits_t[:, 1])

            def output(single_z):
                return physical_q(raw_action(single_z[None]))[0]

            dls_used = 0
            adam_steps = 0
            reason = "max_steps"

            def fit_adam(starts, max_updates):
                nonlocal adam_steps
                z = torch.nn.Parameter(starts.clone())
                optimizer = torch.optim.Adam([z], lr=0.05)
                best_loss = float("inf")
                best_z = starts[:1].clone()
                stagnant = 0
                stop_reason = "adam_max_steps"
                for step in range(max_updates + 1):
                    tick = time.perf_counter()
                    raw = raw_action(z)
                    actual = physical_q(raw)
                    actual_losses = (actual - target).square().mean(-1)
                    value, choice = actual_losses.detach().min(0)
                    previous = best_loss
                    if float(value) < best_loss:
                        best_loss = float(value)
                        best_z = self._project_z(z.detach())[int(choice):int(choice) + 1].clone()
                    if best_loss <= self.tolerance:
                        stop_reason = "tolerance"
                        break
                    stagnant = stagnant + 1 if previous - best_loss <= max(1e-12, best_loss * 1e-4) else 0
                    if adam_steps >= 8 and stagnant >= 8:
                        stop_reason = "adam_plateau"
                        break
                    if step >= max_updates:
                        break
                    # Straight through action and joint limit clamps keep useful gradients near saturation.
                    unclipped = self.defaults_t + raw * self.scale_t
                    surrogate = unclipped + (actual - unclipped).detach()
                    losses = (surrogate - target).square().mean(-1)
                    optimizer.zero_grad(set_to_none=True)
                    losses.mean().backward()
                    optimizer.step()
                    with torch.no_grad():
                        z.copy_(self._project_z(z))
                    adam_steps += 1
                    self._pause(tick)
                return best_z, best_loss, stop_reason

            def refine_dls(current, current_loss):
                nonlocal dls_used
                stage_budget = max(0, self.dls_steps)
                if stage_budget == 0:
                    return current, current_loss, None
                stop_reason = "dls_max_steps"
                for _ in range(stage_budget):
                    tick = time.perf_counter()
                    jacobian = torch.autograd.functional.jacobian(output, current, vectorize=True)
                    with torch.no_grad():
                        residual = target[0] - output(current)
                        gram = jacobian @ jacobian.T
                        damping = 1e-4 * gram.diag().mean() + 1e-8
                        delta = jacobian.T @ torch.linalg.solve(
                            gram + damping * torch.eye(gram.shape[0], device=self.device), residual,
                        )
                        delta *= min(1.0, 3.0 / max(float(delta.norm()), 1e-12))
                        factors = torch.tensor([0.0, 0.0625, 0.125, 0.25, 0.5, 1.0], device=self.device)
                        candidates = self._project_z(current[None] + factors[:, None] * delta)
                        errors = (physical_q(raw_action(candidates)) - target).square().mean(-1)
                        choice = int(errors.argmin())
                        current = candidates[choice]
                        current_loss = float(errors[choice])
                    dls_used += 1
                    self._pause(tick)
                    if current_loss <= self.tolerance:
                        stop_reason = "tolerance"
                        break
                    if choice == 0:
                        stop_reason = "dls_stationary"
                        break
                return current, current_loss, stop_reason

            cold_start = self.z is None
            adam_budget = max(0, 2 * self.fit_steps) if cold_start else max(0, min(self.fit_steps, 16))
            if cold_start:
                random_z = self._project_z(torch.randn(
                    backward_z.shape, generator=self.generator, device=self.device,
                ))
                initial = torch.cat((random_z, backward_z), dim=0)
                best_z, best_loss, reason = fit_adam(initial, adam_budget)
                if best_loss > self.tolerance:
                    current, best_loss, dls_reason = refine_dls(best_z[0], best_loss)
                    if dls_reason is not None:
                        best_z = current[None]
                        reason = dls_reason
            else:
                warm_z = self._project_z(self.z.detach()).clone()
                candidates = torch.cat((warm_z, backward_z), dim=0)
                with torch.no_grad():
                    candidate_losses = (physical_q(raw_action(candidates)) - target).square().mean(-1)
                warm_loss, backward_loss = (float(value) for value in candidate_losses)
                if warm_loss <= self.tolerance:
                    best_z, best_loss, reason = warm_z, warm_loss, "tolerance"
                else:
                    choice = 0 if warm_loss <= backward_loss else 1
                    best_z = candidates[choice:choice + 1].clone()
                    best_loss = float(candidate_losses[choice])
                    current = best_z[0]
                    current, best_loss, dls_reason = refine_dls(current, best_loss)
                    if dls_reason is not None:
                        best_z = current[None]
                        reason = dls_reason
                    if best_loss > self.tolerance:
                        best_z, best_loss, reason = fit_adam(best_z, adam_budget)
                        if best_loss > self.tolerance:
                            current, best_loss, dls_reason = refine_dls(best_z[0], best_loss)
                            if dls_reason is not None:
                                best_z = current[None]
                                reason = dls_reason
            with torch.no_grad():
                self.z = self._project_z(best_z).detach()
                raw = self.actor(normalized, self.z, self.config.actor_std).mean[0].cpu().numpy()
        current_action = np.clip(raw * self.normalize, -self.action_clip, self.action_clip)
        q_target = np.clip(self.defaults + current_action * self.target_scale, self.limits[:, 0], self.limits[:, 1])
        error = q_target - teacher_final_q_target
        if self.device.startswith("cuda") and self.duty_cycle < 1:
            active = time.perf_counter() - started - self.pause_seconds
            time.sleep(max(0.0, active * (1 / self.duty_cycle - 1) - self.pause_seconds))
        self.rows.append({"step": self.steps, "time": float(self.data.time), "mae_rad": float(np.abs(error).mean()),
                          "rmse_rad": float(np.sqrt(np.square(error).mean())), "max_error_rad": float(np.abs(error).max()),
                          "adam_steps": adam_steps, "dls_steps": dls_used, "stop_reason": reason,
                          "seconds": time.perf_counter() - started})
        self.latents.append(self.z.cpu().numpy()[0].copy())
        self.raw_actions.append(raw.copy())
        self.q_targets.append(q_target.copy())
        self.teacher_targets.append(np.asarray(teacher_final_q_target).copy())
        if self.steps % 100 == 0:
            print(f"[bfm0lp] step={self.steps} q_mae={np.abs(error).mean():.6g} "
                  f"adam={adam_steps} dls={dls_used} stop={reason} seconds={time.perf_counter() - started:.3f}", flush=True)
        return current_action, q_target

    def observe(self, metrics, controller, *, goal_height):
        self.steps += 1
        self.update_success(metrics, controller, goal_height=goal_height)
        self.ever_success |= self.success
        args = controller.args
        self.fell |= float(metrics["root_height"]) < args.fall_root_height or (
            float(metrics["pelvis_up_z"]) < args.fall_upright_threshold
            and float(metrics["root_height"]) < args.fall_tilted_root_height
        )
        self.last_metrics = {name: float(metrics[name]) for name in
                             ("goal_distance", "root_height", "pelvis_up_z", "object_height", "object_speed", "box_upright")}
        return self.post_success_complete

    def close(self, termination_reason, metrics=None):
        if self.closed:
            return
        self.closed = True
        normal = termination_reason in ("max_steps", "task_complete", "normal_exit")
        frozen_after = digest(self.modules) if self.project_enabled else None
        if self.project_enabled and frozen_after != self.frozen_before:
            normal = False
            termination_reason = "frozen_model_changed"
        result = {
            "task": self.task, "mode": "bfm0_teacher_guided_projection" if self.project_enabled else "original_teacher",
            "valid": normal, "success": bool(self.success) if normal else None,
            "ever_success": bool(self.ever_success), "fell": bool(self.fell), "steps": self.steps,
            "termination_reason": termination_reason, "success_steps": self._success_steps,
            "success_required_steps": self._success_required_steps, "post_success_steps": self._post_success_steps,
            "physics_sha256": self.physics_sha256, "initial_qpos": self.initial_qpos.tolist(),
            "initial_qvel": self.initial_qvel.tolist(), "initial_mocap_pos": self.initial_mocap_pos.tolist(),
            "initial_mocap_quat": self.initial_mocap_quat.tolist(), "goal": self.goal.tolist(),
            "final_metrics": self.last_metrics, "control_profile": "unchanged formal Teacher scene and PD",
            "pd": {key: self.control[key] for key in ("stiffness", "damping", "effort_limits", "normalize_action_to")},
            "defaults": self.defaults.tolist(), "target_scale": self.target_scale.tolist(), "joint_limits": self.limits.tolist(),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "seconds": time.perf_counter() - self.started,
            "frozen_sha256_before": self.frozen_before if self.project_enabled else None, "frozen_sha256_after": frozen_after,
            "projection_config": {"fit_steps": self.fit_steps, "dls_steps": self.dls_steps,
                                  "warm_adam_max_steps": min(self.fit_steps, 16),
                                  "solver": "warm_dls_then_adam_dls; cold_adam_then_dls",
                                  "mse_tolerance": self.tolerance, "gpu_duty_cycle": self.duty_cycle,
                                  "cuda_memory_fraction": self.memory_fraction,
                                  "model_dir": str(self.model_dir)} if self.project_enabled else None,
            "scope": "privileged Teacher supplies current-state final target including guards; not a visual or autonomous BFM-Zero agent",
        }
        if self.rows:
            with (self.output / "bfm0lp_projection.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.rows[0])); writer.writeheader(); writer.writerows(self.rows)
            np.savez_compressed(self.output / "bfm0lp_closed_loop_latents.npz", z=np.array(self.latents),
                                raw_action=np.array(self.raw_actions), q_target=np.array(self.q_targets),
                                teacher_q_target=np.array(self.teacher_targets))
            result["projection_mae_rad"] = float(np.mean([row["mae_rad"] for row in self.rows]))
            result["projection_rmse_rad"] = float(np.sqrt(np.mean([row["rmse_rad"] ** 2 for row in self.rows])))
            result["optimizer_stop_reasons"] = {name: sum(row["stop_reason"] == name for row in self.rows)
                                                for name in sorted({row["stop_reason"] for row in self.rows})}
        (self.output / "bfm0lp_evaluation.json").write_text(json.dumps(result, indent=2))
