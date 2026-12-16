"""Nonprivileged PL-BC execution in the existing native MuJoCo task scenes.

Only ``TaskPolicy.step`` is a deployment policy. Scene initialization and
``_evaluate_state`` own simulator ground truth; neither feeds it to the policy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import runpy
import shlex
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")

import h5py
import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from humanoidverse.agents.buffers.object_state import ObjectStateRecorder
from humanoidverse.agents.buffers.plbc import TASKS, _goal_in_initial_heading, bfm0_control_spec, encode_depth_mm, load_manifest, preprocess_depth
from humanoidverse.agents.plbc.model import ActionMapping, FrozenBFM0, PerceptiveLatentPolicy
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
    _compose_d435i_video_frame,
    _d435i_video_shape,
    _joint_addresses,
    _physical_hand_contacts,
    _render_d435i,
    _world_body_velocity,
)
from humanoidverse.utils.helpers import D435I_CONFIG
from humanoidverse.utils.robot_spec import load_robot_training_spec


class TaskPolicy:
    """Public set_task/set_latent/reset/step interface; no simulator handle."""

    def __init__(self, student, bfm0, native_bank=None):
        self.student, self.bfm0 = student, bfm0
        self.native_bank = native_bank
        self.task = None
        self.command = None
        self.latent = None
        self.reset()

    def reset(self):
        self.hidden = None

    def set_task(self, task_name, task_parameters=None):
        parameters = task_parameters or {}
        aliases = {"push": "push_box", "carry": "carry_box", "kick": "kick_box"}
        task = aliases.get(task_name, task_name)
        if task in TASKS:
            # Goal is an external command expressed in the initial robot frame.
            self.command = torch.zeros(1, 1, 6, device=self.bfm0.device)
            self.command[0, 0, TASKS.index(task)] = 1.0
            self.command[0, 0, 3:] = torch.as_tensor(parameters["goal"], device=self.bfm0.device)
        elif task in ("stand", "walk"):
            velocity = torch.tensor(parameters.get("velocity", [0.0, 0.0, 0.0]), dtype=torch.float32)
            bank_velocity = torch.as_tensor(self.native_bank["velocity"], dtype=torch.float32)
            index = int((bank_velocity - velocity).square().sum(-1).argmin())
            self.latent = torch.as_tensor(self.native_bank["z"][index], device=self.bfm0.device).reshape(1, -1)
        elif task == "native_latent":
            self.set_latent(parameters["z"])
            return
        else:
            raise ValueError(f"Unknown task: {task_name}")
        self.task = task
        self.reset()  # Explicit task initialization, never an oracle phase change.

    def set_latent(self, z):
        self.latent = self.bfm0.project_z(torch.as_tensor(z, device=self.bfm0.device).float().reshape(1, -1))
        self.task = "native_latent"
        self.reset()

    @torch.no_grad()
    def step(self, observation):
        obs = {key: observation[key] for key in ("state", "last_action", "history_actor")}
        if self.task in TASKS:
            proprio = torch.cat((obs["state"], obs["last_action"]), -1)
            with torch.autocast(device_type=self.bfm0.device.type, dtype=torch.bfloat16,
                                enabled=self.bfm0.amp and self.bfm0.device.type == "cuda"):
                z, self.hidden = self.student(
                    observation["depth"][:, None], proprio[:, None], self.command, self.hidden,
                )
            latent = z[:, 0].float()
        else:
            latent = self.latent
        return {"raw_action": self.bfm0.raw_action(obs, latent), "z": latent}


def load_policy(checkpoint_path, bfm0_model_dir, device, native_bank=None):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    bfm = FrozenBFM0(Path(bfm0_model_dir), device)
    if saved["bfm0_checkpoint_hash"] != bfm.checkpoint_hash:
        raise ValueError("Student checkpoint belongs to a different BFM0 checkpoint")
    student = PerceptiveLatentPolicy(**saved["student_config"])
    student.load_state_dict(saved["student"], strict=True)
    student.to(device).eval()
    bank = torch.load(native_bank, map_location="cpu", weights_only=False) if native_bank else None
    if bank is not None and bank["bfm0_checkpoint_hash"] != bfm.checkpoint_hash:
        raise ValueError("Native latent bank belongs to another BFM0 checkpoint")
    return TaskPolicy(student, bfm, bank)


def _scene(record, project_root):
    """Recompile the original task XML, including Carry support platforms."""
    parameters = record["scene_parameters"]
    spec = record["control_spec"]
    previous_cwd = Path.cwd()
    os.chdir(project_root)
    try:
        training = load_robot_training_spec(record["scene_paths"]["robot_config"])
    finally:
        os.chdir(previous_cwd)
    box = dict(parameters["box_config"])
    if parameters.get("box_size") is not None:
        box["half_size"] = (np.asarray(parameters["box_size"]) / 2).tolist()
    if parameters.get("box_mass") is not None:
        box["mass"] = parameters["box_mass"]
    if parameters.get("box_friction") is not None:
        box["sim2sim_box_friction"] = parameters["box_friction"]
    if parameters.get("box_condim") is not None:
        box["sim2sim_box_condim"] = parameters["box_condim"]
    model = _build_model(Path(record["scene_paths"]["robot_xml"]), box, render_size=480,
                         enable_d435i=True, show_goal_marker=True)
    joints = spec["joint_names"]
    qpos_address, qvel_address = _joint_addresses(model, joints)
    model.dof_armature[qvel_address] = spec["armature"]
    model.dof_frictionloss[qvel_address] = spec["frictionloss"]
    hand_ids = tuple(model.body(name).id for name in training.robot.hands)
    if parameters.get("hand_friction") is not None:
        for body in hand_ids:
            model.geom_friction[model.geom_bodyid == body] = parameters["hand_friction"]
    if record["task"] == "carry_box":
        # The original Carry launcher excludes robot/support collisions.
        box_id = model.geom(BOX_GEOM_NAME).id
        model.geom_contype[box_id] |= 2
        model.geom_conaffinity[box_id] |= 2
        for name in ("initial_box_support", "target_box_support"):
            geom = model.geom(name).id
            model.geom_contype[geom] = model.geom_conaffinity[geom] = 2
    return model, box, training, qpos_address, qvel_address, hand_ids


def _evaluate_state(model, data, record, box_cfg, hands, success_state):
    """Ground-truth evaluator only. Its result is never passed to TaskPolicy."""
    base = model.body("pelvis").id
    box_body = model.body(BOX_BODY_NAME).id
    box_geom = model.geom(BOX_GEOM_NAME).id
    position = data.xpos[box_body].copy()
    velocity, _ = _world_body_velocity(model, data, box_body)
    contact = _physical_hand_contacts(model, data, box_geom_id=box_geom, hand_body_ids=hands)
    foot_contact = False
    leg_contact = False
    for c in data.contact[:data.ncon]:
        other = int(c.geom2) if c.geom1 == box_geom else int(c.geom1) if c.geom2 == box_geom else -1
        if other >= 0:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[other])) or ""
            foot_contact |= "ankle" in name or "foot" in name
            leg_contact |= any(part in name for part in ("hip", "knee", "shin", "ankle", "foot"))
    params = record["scene_parameters"]
    metrics = {
        "goal_distance": float(np.linalg.norm(position[:2] - np.asarray(record["goal_position"])[:2])),
        "object_height": float(position[2]), "object_speed": float(np.linalg.norm(velocity)),
        "box_upright": float(np.clip(data.geom_xmat[box_geom].reshape(3, 3)[2, 2], 0, 1)),
        "root_height": float(data.xpos[base, 2]),
        "pelvis_up_z": float(data.xmat[base].reshape(3, 3)[2, 2]),
        "bilateral_contact": bool(np.all(contact)),
        "lift": float(np.clip((position[2] - box_cfg["ground_center_height"]) / box_cfg.get("lift_height", .35), 0, 1)),
        "robot_box_distance": float(np.linalg.norm(position[:2] - data.xpos[base, :2])),
        "left_contact": bool(contact[0]), "right_contact": bool(contact[1]), "foot_contact": bool(foot_contact),
        "leg_contact": bool(leg_contact),
        "root_speed": float(np.linalg.norm(_world_body_velocity(model, data, base)[0][:2])),
    }
    args = SimpleNamespace(**params)
    # Keep the recorder's physical success predicate, without a task controller.
    controller = SimpleNamespace(args=args)
    if record["task"] == "carry_box":
        controller.terminal_radius = .195
        controller.terminal_speed = .15
        controller.terminal_steps_required = 10
        controller.target_box_z = record["goal_position"][2]
    ObjectStateRecorder.update_success(success_state, metrics, controller,
                                       goal_height=record["goal_position"][2])
    fallen = metrics["root_height"] < args.fall_root_height or (
        metrics["pelvis_up_z"] < args.fall_upright_threshold
        and metrics["root_height"] < args.fall_tilted_root_height
    )
    return metrics, fallen, position


def run_episode(policy, record, dataset_root, output_dir, *, project_root, max_steps=3000, save_video=False, mode="interaction"):
    """Execute only Student/native actions, without constructing a Teacher."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Legacy checkpoints retain their original manifest hash and Teacher observations.
    spec = record["control_spec"]
    if spec.get("profile") != "g1_29dof_bfm_zero":
        spec = bfm0_control_spec(spec)
    model, box_cfg, training, qa, va, hands = _scene({**record, "control_spec": spec}, project_root)
    data = mujoco.MjData(model)
    defaults = np.asarray(spec["defaults"])
    mapping = ActionMapping(spec, policy.bfm0.device)
    actuators = _actuator_indices(model, spec["joint_names"])
    box_joint = model.joint(BOX_JOINT_NAME).id
    ba = int(model.jnt_qposadr[box_joint])
    with h5py.File(Path(dataset_root) / record["path"], "r") as source:
        initial_state = source["state"][0]
        previous_action = source["last_action"][0].copy()
        initial_history = source["history_actor"][0].copy()
    data.qpos[:3] = record["initial_robot_position"]
    data.qpos[3:7] = record["initial_robot_rotation"]
    data.qpos[qa] = defaults + initial_state[:29]
    data.qvel[va] = initial_state[29:58]
    data.qpos[ba:ba + 3] = record["initial_box_position"]
    data.qpos[ba + 3:ba + 7] = record["initial_box_rotation"]
    if mode != "interaction":
        w, x, y, z = record["initial_robot_rotation"]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        data.qpos[2] = .8
        data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        data.qpos[qa] = defaults
        data.qvel[:] = 0
        previous_action = np.zeros(29, np.float32)
        initial_history = np.zeros(372, np.float32)
    if mode in ("stand", "walk", "walk_turn", "walk_stop"):
        # Native locomotion is checked on unobstructed floor in the same task model.
        # This is scene initialization, never an online state-based policy correction.
        data.qpos[ba:ba + 2] += 100.0
    goal_id = model.geom(GOAL_GEOM_NAME).id
    model.geom_pos[goal_id] = record["goal_position"]
    mujoco.mj_forward(model, data)
    observer = ActorObservation(device=policy.bfm0.device, default_dof_pos=defaults,
                                target_object_pos=np.zeros(3), hand_contact_offsets=np.zeros((2, 3)),
                                include_hand_spatial=True)
    cursor = 0
    for key in sorted(observer.history):
        size = observer.history[key].numel()
        observer.history[key].copy_(torch.as_tensor(initial_history[cursor:cursor + size],
                                                   device=policy.bfm0.device).reshape_as(observer.history[key]))
        cursor += size
    external_goal = _goal_in_initial_heading(record)
    policy.set_task(record["task"] if mode == "interaction" else "stand" if mode == "stand" else "walk",
                    {"goal": external_goal, "velocity": [0.0 if mode == "stand" else 0.3, 0, 0]})
    if mode == "interaction_to_native":
        policy.set_task(record["task"], {"goal": external_goal})
    renderer = mujoco.Renderer(model, height=D435I_CONFIG.height, width=D435I_CONFIG.width)
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[list(D435I_CONFIG.enabled_geom_groups)] = 1
    option.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = D435I_CONFIG.use_textures
    camera = third_person = video = None
    if save_video:
        import imageio_ffmpeg
        import mediapy as media
        media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
        third_person = mujoco.Renderer(model, height=480, width=480)
        camera = mujoco.MjvCamera()
        camera.distance, camera.azimuth, camera.elevation = 5, 135, -15
        video = media.VideoWriter(str(output_dir / "plbcv0_rollout.mp4"), shape=_d435i_video_shape(480), fps=25)
        video.__enter__()
    success_state = SimpleNamespace(task=record["task"], success=False, _success_steps=0,
                                     _success_required_steps=0, _post_success_steps=0, post_success_steps=100)
    rows = []
    previous_raw = previous_z = None
    start_root = data.qpos[:3].copy()
    initial_yaw = np.arctan2(2 * (data.qpos[3] * data.qpos[6] + data.qpos[4] * data.qpos[5]),
                             1 - 2 * (data.qpos[5] ** 2 + data.qpos[6] ** 2))
    start_box = data.qpos[ba:ba + 3].copy()
    initial_goal_distance = np.linalg.norm(start_box[:2] - np.asarray(record["goal_position"])[:2])
    initial_robot_box_distance = float(np.linalg.norm(start_box[:2] - start_root[:2]))
    ever_fell = ever_contact = ever_foot = False
    foot_origin = None
    first_fall_step = None
    latency = []
    try:
        for step in range(max_steps):
            switch_step = min(150, max_steps // 2) if mode in ("native_to_interaction", "interaction_to_native") else max_steps // 2
            if step == switch_step:
                if mode == "native_to_interaction":
                    # A new external task starts a new legal robot-local command frame.
                    base = model.body(training.robot.base_body).id
                    external_goal = _goal_in_initial_heading({
                        "initial_robot_position": data.xpos[base],
                        "initial_robot_rotation": data.xquat[base],
                        "goal_position": record["goal_position"],
                    })
                    policy.set_task(record["task"], {"goal": external_goal})
                elif mode == "interaction_to_native" or mode == "walk_stop":
                    policy.set_task("stand")
                elif mode == "walk_turn":
                    policy.set_task("walk", {"velocity": [0, 0, .4]})
            base_id = model.body(training.robot.base_body).id
            _, angular_velocity = _world_body_velocity(model, data, base_id)
            observation = observer.build_proprio(
                dof_pos=data.qpos[qa], dof_vel=data.qvel[va], base_quat_wxyz=data.xquat[base_id],
                base_ang_vel_world=angular_velocity, current_action=previous_action,
            )
            rgb, depth_m, _ = _render_d435i(renderer, data, render_rgb=save_video, goal_geom_id=goal_id,
                                           scene_option=option)
            depth_mm = encode_depth_mm(depth_m)
            observation["depth"] = preprocess_depth(torch.as_tensor(depth_mm, device=policy.bfm0.device))[None]
            # Evaluation truth and optional training-only oracle never enter this call.
            if policy.bfm0.device.type == "cuda":
                torch.cuda.synchronize(policy.bfm0.device)
            tick = time.perf_counter()
            action = policy.step(observation)
            if policy.bfm0.device.type == "cuda":
                torch.cuda.synchronize(policy.bfm0.device)
            latency.append((time.perf_counter() - tick) * 1000)
            raw = action["raw_action"]
            q_target = mapping(raw).detach().cpu().numpy()[0]
            previous_action = mapping.current_action(raw).detach().cpu().numpy()[0]
            raw_np = raw[0].cpu().numpy()
            z_np = action["z"][0].cpu().numpy()
            if not np.isfinite(raw_np).all() or not np.isfinite(z_np).all():
                raise FloatingPointError("Nonfinite policy output cannot count as a valid rollout")
            action_change = 0.0 if previous_raw is None else float(np.abs(raw_np - previous_raw).mean())
            z_change = 0.0 if previous_z is None else float(np.linalg.norm(z_np - previous_z))
            previous_raw, previous_z = raw_np.copy(), z_np.copy()
            if video is not None and step % 2 == 0:
                camera.lookat[:] = data.xpos[base_id]
                third_person.update_scene(data, camera=camera)
                video.add_image(_compose_d435i_video_frame(third_person.render(), rgb, depth_m))
            for _ in range(round(CONTROL_DT / SIM_DT)):
                data.ctrl[actuators] = np.clip(
                    np.asarray(spec["kp"]) * (q_target - data.qpos[qa]) - np.asarray(spec["kd"]) * data.qvel[va],
                    -np.asarray(spec["effort"]), np.asarray(spec["effort"]),
                )
                mujoco.mj_step(model, data)
            if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
                    or abs(data.time - (step + 1) * CONTROL_DT) > 1e-7):
                raise FloatingPointError("Nonfinite physics or a MuJoCo automatic reset invalidated this episode")
            metrics, fallen, box_position = _evaluate_state(model, data, record, box_cfg, hands, success_state)
            if fallen and first_fall_step is None:
                first_fall_step = step
            ever_fell |= fallen
            ever_contact |= metrics["left_contact"] or metrics["right_contact"]
            if metrics["foot_contact"] and foot_origin is None:
                foot_origin = box_position.copy()
            ever_foot |= metrics["foot_contact"]
            rows.append({"step": step, "time": (step + 1) * CONTROL_DT, "mode": policy.task, **metrics,
                         "success": success_state.success, "fallen": fallen, "action_change": action_change,
                         "z_change": z_change, "root_displacement": float(np.linalg.norm(data.qpos[:2] - start_root[:2])),
                         "root_yaw": float(np.arctan2(2 * (data.qpos[3] * data.qpos[6] + data.qpos[4] * data.qpos[5]),
                                                        1 - 2 * (data.qpos[5] ** 2 + data.qpos[6] ** 2))),
                         "object_displacement": float(np.linalg.norm(box_position[:2] - start_box[:2]))})
            if mode == "interaction" and ObjectStateRecorder.post_success_complete.fget(success_state):
                break
    finally:
        if video is not None:
            video.__exit__(None, None, None)
            third_person.close()
        renderer.close()
    with (output_dir / "plbcv0_trace.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    final = rows[-1]
    min_robot_box_distance = min(r["robot_box_distance"] for r in rows)
    approach_distance_reduction = initial_robot_box_distance - min_robot_box_distance
    progress = float(np.clip((initial_goal_distance - final["goal_distance"]) / max(initial_goal_distance, 1e-6), -1, 1))
    result = {
        "episode_id": record["episode_id"], "task": record["task"], "mode": mode, "steps": len(rows),
        "success": bool(success_state.success), "fell": bool(ever_fell), "contact": bool(ever_contact),
        "foot_contact": bool(ever_foot), "progress": progress,
        "approached": min_robot_box_distance < .8 and approach_distance_reduction >= .2,
        "min_robot_box_distance": min_robot_box_distance,
        "approach_distance_reduction": approach_distance_reduction,
        "bilateral_contact": any(r["bilateral_contact"] for r in rows),
        "leg_contact": any(r["leg_contact"] for r in rows),
        "survival_seconds": (first_fall_step + 1 if first_fall_step is not None else len(rows)) * CONTROL_DT,
        "max_object_height": max(r["object_height"] for r in rows),
        "object_displacement": final["object_displacement"], "goal_distance": final["goal_distance"],
        "max_lift_above_initial_m": float(max(r["object_height"] for r in rows) - start_box[2]),
        "box_upright": final["box_upright"], "root_displacement": final["root_displacement"],
        "foot_following_displacement": 0.0 if foot_origin is None else float(np.linalg.norm(
            data.qpos[ba:ba + 2] - foot_origin[:2])),
        "action_change_mean": float(np.mean([r["action_change"] for r in rows])),
        "z_change_mean": float(np.mean([r["z_change"] for r in rows])),
        "policy_latency_ms": float(np.mean(latency)), "policy_latency_p95_ms": float(np.percentile(latency, 95)),
        "termination_reason": "task_complete" if ObjectStateRecorder.post_success_complete.fget(success_state) else "max_steps",
        "bfm0_checkpoint_hash": policy.bfm0.checkpoint_hash,
        "input_contract": "depth,state64,last_action29,history372,external_command6",
        "control_profile": spec["profile"],
        "teacher_calls": 0,
    }
    if mode != "interaction":
        yaw_change = float(np.unwrap([initial_yaw] + [r["root_yaw"] for r in rows])[-1] - initial_yaw)
        final_speed = float(np.mean([r["root_speed"] for r in rows[-50:]]))
        moved = max(r["root_displacement"] for r in rows) >= .3
        requirement = {
            "stand": final["root_displacement"] <= .3,
            "walk": moved,
            "walk_turn": moved and abs(yaw_change) >= .2,
            "walk_stop": moved and final_speed <= .15,
            "native_to_interaction": progress > 0,
            "interaction_to_native": final_speed <= .15,
        }[mode]
        result.update(native_success=bool(not ever_fell and requirement), yaw_change_rad=yaw_change,
                      final_speed_m_s=final_speed,
                      native_criterion="no fall plus mode-specific displacement/turn/stop/interaction progress")
    (output_dir / "plbcv0_result.json").write_text(json.dumps(result, indent=2))
    return result


def evaluate_checkpoint(checkpoint_path, manifest_path, split="val", output_dir=None, bfm0_model_dir=None,
                        device="cuda", max_steps=3000, save_video=False, native_bank=None, native_checks=False):
    manifest = load_manifest(manifest_path)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actual_manifest_hash = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    if saved["manifest_sha256"] != actual_manifest_hash:
        raise ValueError("Evaluation manifest differs from the training split")
    policy = load_policy(checkpoint_path, bfm0_model_dir, device, native_bank)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if split == "test" and (output / "plbcv0_summary.json").exists():
        raise FileExistsError("Preserve the existing final test result; use a separately named output for a deliberate new test")
    records = [r for r in manifest["episodes"] if r["split"] == split]
    trials = []
    for record in records:
        print(f"[plbcv0-eval] start {split} {record['episode_id']}", flush=True)
        result = run_episode(policy, record, manifest["dataset_root"], output / record["episode_id"],
                             project_root=manifest["project_root"], max_steps=max_steps, save_video=save_video)
        trials.append(result)
        print(f"[plbcv0-eval] done {record['episode_id']} success={result['success']} "
              f"fell={result['fell']} progress={result['progress']:.3f}", flush=True)
    native_trials = []
    if native_checks:
        for mode in ("stand", "walk", "walk_turn", "walk_stop"):
            native_trials.append(run_episode(policy, records[0], manifest["dataset_root"], output / mode,
                                              project_root=manifest["project_root"], max_steps=max_steps, save_video=save_video, mode=mode))
        for task in TASKS:
            record = next(r for r in records if r["task"] == task)
            for mode in ("native_to_interaction", "interaction_to_native"):
                native_trials.append(run_episode(policy, record, manifest["dataset_root"], output / f"{task}_{mode}",
                                                  project_root=manifest["project_root"], max_steps=max_steps,
                                                  save_video=save_video, mode=mode))
    by_task = {}
    for task in TASKS:
        group = [r for r in trials if r["task"] == task]
        if not group:
            continue
        by_task[task] = {"episodes": len(group), "success_rate": float(np.mean([r["success"] for r in group])),
                         "fall_rate": float(np.mean([r["fell"] for r in group])),
                         "progress": float(np.mean([r["progress"] for r in group]))}
        for name in ("contact", "foot_contact", "leg_contact", "approached", "bilateral_contact"):
            by_task[task][name + "_rate"] = float(np.mean([r[name] for r in group]))
        for name in ("survival_seconds", "object_displacement", "goal_distance", "max_lift_above_initial_m",
                     "box_upright", "foot_following_displacement", "action_change_mean", "z_change_mean", "policy_latency_ms"):
            by_task[task][name + "_mean"] = float(np.mean([r[name] for r in group]))
    summary = {name: float(np.mean([group[name] for group in by_task.values()]))
               for name in ("success_rate", "fall_rate", "progress")}
    summary.update({"by_task": by_task, "trials": trials, "native_trials": native_trials,
                    "split": split, "manifest_sha256": actual_manifest_hash,
                    "bfm0_checkpoint_hash": policy.bfm0.checkpoint_hash,
                    "student_checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
                    "source_hashes": {r["episode_id"]: r["sha256"] for r in records}})
    policy.bfm0.audit()
    (output / "plbcv0_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def evaluate_native_bank(args):
    """Evaluate native control independently of Student training."""
    manifest = load_manifest(args.manifest)
    record = next(r for r in manifest["episodes"] if r["split"] == "val")
    bfm = FrozenBFM0(args.bfm0_model_dir, args.device)
    bank = torch.load(args.native_bank, map_location="cpu", weights_only=False)
    if bank["bfm0_checkpoint_hash"] != bfm.checkpoint_hash:
        raise ValueError("Native bank belongs to another BFM0 checkpoint")
    policy = TaskPolicy(None, bfm, bank)
    trials = [run_episode(policy, record, manifest["dataset_root"], args.output_dir / mode,
                          project_root=manifest["project_root"], max_steps=args.max_steps,
                          save_video=args.save_video, mode=mode)
              for mode in ("stand", "walk", "walk_turn", "walk_stop")]
    bfm.audit()
    (args.output_dir / "plbcv0_native_summary.json").write_text(json.dumps(trials, indent=2))


class DaggerCollection:
    """Training-only hook: query the original Teacher, execute only the Student.

    Instantiated only by the explicit DAgger worker. The ordinary nonprivileged
    evaluator never imports or constructs an I-BFM controller or Teacher.
    """

    @classmethod
    def from_environment(cls, task, robot_training, defaults, target_scale, limits, model, data, goal):
        output = os.environ.get("UFO_PLBC_DAGGER_DIR")
        if output is None:
            return None
        return cls(Path(output), task, robot_training, defaults, target_scale, limits, model, data, goal)

    def __init__(self, output, task, training, defaults, scale, limits, model, data, goal):
        self.output, self.task = output, task
        source = json.loads(Path(os.environ["UFO_PLBC_DAGGER_RECORD"]).read_text())
        self.source = source
        self.policy = load_policy(os.environ["UFO_PLBC_CHECKPOINT"], os.environ["UFO_PLBC_BFM0_DIR"],
                                  os.environ.get("UFO_PLBC_DEVICE", "cuda"))
        self.spec = source["control_spec"]
        # The original run supplies the actual mapping used by its PD loop.
        if not (np.allclose(self.spec["defaults"], defaults)
                and np.allclose(self.spec["target_scale"], scale)
                and np.allclose(self.spec["limits"], limits)):
            raise ValueError("DAgger Teacher control mapping differs from the frozen dataset contract")
        self.mapping = ActionMapping(self.spec, self.policy.bfm0.device)
        base = model.body(training.robot.base_body).id
        external = {"initial_robot_position": data.xpos[base].tolist(),
                    "initial_robot_rotation": data.xquat[base].tolist(), "goal_position": np.asarray(goal).tolist()}
        self.policy.set_task(task, {"goal": _goal_in_initial_heading(external)})
        self.rows = []

    def step(self, observation, teacher_q_target, depth_m):
        legal = {key: observation[key][..., :64] if key == "state" else observation[key]
                 for key in ("state", "last_action", "history_actor")}
        legal = {key: value.detach().to(self.policy.bfm0.device) for key, value in legal.items()}
        mm = encode_depth_mm(depth_m)
        legal["depth"] = preprocess_depth(torch.as_tensor(mm, device=self.policy.bfm0.device))[None]
        output = self.policy.step(legal)
        self.rows.append({"depth_mm": mm, **{k: v[0].cpu().numpy().copy() for k, v in legal.items() if k != "depth"},
                          "command": self.policy.command[0, 0].cpu().numpy().copy(),
                          "actions/q_target": np.asarray(teacher_q_target, np.float32).copy(),
                          "timestamp": np.float64(len(self.rows) * CONTROL_DT),
                          "terminated": np.uint8(0), "truncated": np.uint8(0)})
        raw = output["raw_action"]
        return (self.mapping.current_action(raw)[0].cpu().numpy(), self.mapping(raw)[0].cpu().numpy())

    def close(self, reason):
        self.policy.bfm0.audit()
        if not self.rows:
            return
        self.output.mkdir(parents=True, exist_ok=True)
        self.rows[-1]["truncated"] = np.uint8(1)
        with h5py.File(self.output / "plbcv0_dagger.h5", "x") as file:
            file.attrs.update({"episode_id": self.source["dagger_episode_id"], "task": self.task, "split": "train",
                               "num_steps": len(self.rows), "termination_reason": reason,
                               "source_episode_id": self.source["episode_id"], "round": self.source["dagger_round"],
                               "source_dataset_hash": self.source["sha256"],
                               "control_spec_json": json.dumps(self.spec),
                               "bfm0_checkpoint_hash": self.policy.bfm0.checkpoint_hash, "finalized": 0})
            file.require_group("actions")
            for key in self.rows[0]:
                values = np.stack([row[key] for row in self.rows])
                file.create_dataset(key, data=values, compression="lzf", chunks=(min(64, len(values)), *values.shape[1:]))
            file.attrs["finalized"] = int(reason == "max_steps")


def _dagger_worker():
    """Run the unmodified original controller as a training-only label source."""
    record = json.loads(Path(os.environ["UFO_PLBC_DAGGER_RECORD"]).read_text())
    task = record["task"]
    root = Path(__file__).resolve().parents[1]
    entry = {"push_box": "two_stage_timed_acquire_sim2sim.py", "carry_box": "z_aware_height_banded_sim2sim.py",
             "kick_box": "kick_box_sim2sim.py"}[task]
    module = runpy.run_path(str(root / "tasks" / task / entry), run_name="plbcv0_dagger_teacher")
    if task == "carry_box":
        runtime = module["_load_controller_stack"](module["_load_rolling_guard"]())
        module["_install_platform_collision_filter"](runtime)
        module["_install_height_banded_controller"](runtime)
    else:
        runtime = module["runtime"] if task == "push_box" else module["module"]
    args = runtime.parse_args()
    project = Path(os.environ["UFO_PLBC_ASSET_ROOT"])
    parameters = record["scene_parameters"]
    for key, current in vars(args).items():
        if key not in parameters or isinstance(parameters[key], dict):
            continue
        value = parameters[key]
        if isinstance(current, Path) and value is not None:
            text = str(value).replace("\\", "/")
            value = project / text.split("/ibfm/", 1)[-1] if "/ibfm/" in text else project / text
        setattr(args, key, value)
    args.robot_config = Path(record["scene_paths"]["robot_config"])
    args.motion_cache = Path(record["scene_paths"]["motion_cache"])
    args.model_folder = project / "tasks" / ("carry_box" if task == "carry_box" else "common") / "checkpoint_ref"
    args.max_steps = int(os.environ["MAX_STEPS"])
    args.save_mp4, args.viewer = False, False
    args.device = "cpu"
    args.fall_at_seconds = None
    args.box_drop_force_n = 0
    args.relocate_after_complete_seconds = 1e12
    output = Path(os.environ["UFO_PLBC_DAGGER_DIR"])
    args.output_path = output / "plbcv0_teacher.mp4"
    args.trace_csv = output / "plbcv0_teacher_trace.csv"
    args.summary_path = output / "plbcv0_teacher_summary.json"
    runtime._load_box_config = lambda _: dict(parameters["box_config"])
    # Relative mesh/XML references belong to the original read-only asset tree.
    os.chdir(project)
    runtime.run(args)


def collect_dagger(args):
    """At most three explicitly numbered rounds, always from training scenes."""
    manifest = load_manifest(args.manifest)
    policy_state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if policy_state["manifest_sha256"] != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
        raise ValueError("DAgger checkpoint and manifest must describe the same training split")
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = {"checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                "manifest_sha256": policy_state["manifest_sha256"], "round": args.round,
                "episodes_per_task": args.episodes_per_task, "max_steps": args.max_steps, "seed": args.seed}
    settings["implementation_sha256"] = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("humanoidverse/plbc_sim2sim.py", "humanoidverse/agents/plbc/model.py",
                     "tasks/push_box/controller_snapshot/carry_phased_sim2sim.py",
                     "tasks/common/controller_snapshot/carry_base/controller_snapshot/carry_phased_sim2sim.py",
                     "tasks/kick_box/run_record_cpu_compatible.sh",
                     "tasks/kick_box/controller_snapshot/carry_phased_sim2sim.py")
    }
    settings_path = output / "plbcv0_dagger_config.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("DAgger output belongs to a different checkpoint, split, or round configuration")
    settings_path.write_text(json.dumps(settings, indent=2))
    records = [r for r in manifest["episodes"] if r["split"] == "train" and r.get("kind") != "dagger"]
    rng = np.random.default_rng(args.seed + args.round)
    additions = []
    for task in TASKS:
        candidates = [r for r in records if r["task"] == task]
        selected = rng.choice(len(candidates), min(args.episodes_per_task, len(candidates)), replace=False)
        for index, chosen in enumerate(selected):
            record = dict(candidates[int(chosen)])
            episode_id = f"plbcv0_r{args.round}_{task}_{index:03d}"
            case = output / episode_id
            case.mkdir(parents=True, exist_ok=True)
            record.update(dagger_round=args.round, dagger_episode_id=episode_id)
            record_path = case / "plbcv0_source.json"
            record_path.write_text(json.dumps(record, indent=2))
            launcher = root / "tasks" / task / "run_interactive.sh"
            env = os.environ.copy()
            for name, value in record["scene_parameters"].get("sampling_environment", {}).items():
                if "/ibfm/" in value:
                    value = str(Path(manifest["project_root"]) / value.split("/ibfm/", 1)[1])
                env[name] = value
            # DAgger labels must come from the original Teacher, without BFM0 projection.
            env.pop("UFO_BFM0_EVAL_DIR", None)
            env.update({"UFO_PLBC_DAGGER_DIR": str(case), "UFO_PLBC_DAGGER_RECORD": str(record_path),
                        "UFO_PLBC_CHECKPOINT": str(args.checkpoint.resolve()), "UFO_PLBC_BFM0_DIR": str(args.bfm0_model_dir.resolve()),
                        "UFO_PLBC_ASSET_ROOT": manifest["project_root"], "UFO_PLBC_DEVICE": args.device,
                        "HEADLESS": "1", "VIEWER": "0", "SAVE_MP4": "0", "MAX_STEPS": str(args.max_steps),
                        "UFO_D435I_CAPTURE": "1", "UFO_COLLECT_OBJECT_STATE": "0", "MUJOCO_GL": "egl",
                        "MUJOCO_GL_BACKEND": "egl", "CONTROLLER_SCRIPT": str(root / "humanoidverse/plbc_sim2sim.py"),
                        "OUTPUT_ROOT": str(case / "original"), "SCENE_DIR": str(case / "scene"),
                        "RECORD_TAG": episode_id, "PYTHONDONTWRITEBYTECODE": "1",
                        "UFO_PUSH_CUDA_VISIBLE_DEVICES": args.gpu_id, "GPU_ID": args.gpu_id,
                        "TIMED_ACQUIRE_SETTLE_DIR": str(Path(manifest["project_root"]) / "tasks/push_box/latents/selected/acquire_hand_layout_v2"),
                        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": str(root)})
            if task == "carry_box":
                env["SCENE_DIR"] = str(Path(record["scene_paths"]["robot_config"]).parent)
                env["PLBC_INITIAL_DISTANCE"] = str(record["scene_parameters"]["initial_distance"])
            elif task == "kick_box":
                # Kick launches Python from a second shell script.
                env["UFO_PLBC_PYTHON"] = sys.executable
            target = case / "plbcv0_dagger.h5"
            if not target.exists():
                text = launcher.read_text().replace('${BASH_SOURCE[0]}', '$0')
                text = text.replace('.venv/bin/python', shlex.quote(sys.executable))
                if task == "carry_box":
                    # Reuse the stored training scene read-only, without rebuilding or overwriting it.
                    begin = text.index('SCENE_DIR="${scene_dir}" \\\nTARGET_HEIGHT=')
                    end = text.index('SCENE_DIR="${scene_dir}" \\\nSCENE_SEED=', begin)
                    text = text[:begin] + 'initial_distance="${PLBC_INITIAL_DISTANCE}"\n\n' + text[end:]
                    text = text.replace('"${script_dir}/z_aware_height_banded_sim2sim.py"',
                                        '"${repo_root}/humanoidverse/plbc_sim2sim.py"')
                command = ["bash", "-c", text, str(launcher), episode_id]
                with (case / "plbcv0_collect.log").open("w") as log:
                    subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            with h5py.File(target, "r") as file:
                if not file.attrs["finalized"]:
                    raise ValueError(f"Incomplete DAgger episode: {target}")
                length = int(file.attrs["num_steps"])
            original_id, original_hash = record["episode_id"], record["sha256"]
            for key in ("sequence_ranges", "valid_frame_ranges", "valid_frames", "issues", "warnings", "source_sha256"):
                record.pop(key, None)
            record.update(episode_id=episode_id, path=str(target), kind="dagger", split="train", length=length,
                          sha256=hashlib.sha256(target.read_bytes()).hexdigest(), source_episode_id=original_id,
                          source_dataset_hash=original_hash, success=-1, finalized=True, usable=True)
            additions.append(record)
    old_ids = {r["episode_id"] for r in manifest["episodes"]}
    if old_ids & {r["episode_id"] for r in additions}:
        raise ValueError("This DAgger round is already in the manifest")
    manifest.pop("records", None)
    manifest["episodes"].extend(additions)
    manifest["original_manifest_sha256"] = manifest.get("original_manifest_sha256", policy_state["manifest_sha256"])
    (output / "plbcv0_manifest.json").write_text(json.dumps(manifest, indent=2))


@torch.no_grad()
def prepare_native_bank(args):
    """Official reward-weighted backward inference, performed offline only."""
    from humanoidverse.carry_speed_latent_sweep import sample_replay_rank
    from humanoidverse.get_up_reward_inference import compute_get_up_reward

    if args.output.exists():
        raise FileExistsError(f"Preserve the existing native bank: {args.output}")
    bfm = FrozenBFM0(args.bfm0_model_dir, args.device)
    data = sample_replay_rank(args.replay_buffer, sample_count=args.samples, seed=args.seed, rank=0)
    obs = data["next"]["observation"]
    state = obs["state"][:, :64].float()
    qpos, qvel = data["next"]["qpos"], data["next"]["qvel"]
    stand_reward, _ = compute_get_up_reward(qpos, qvel, state, num_dof=29, root_height_threshold=.7,
                                           root_height_sigma=.05, upright_floor=.85, root_speed_sigma=.2,
                                           root_ang_speed_sigma=.5, joint_speed_sigma=2.)
    # Heading-frame linear velocity comes from this offline replay, not deployment GT.
    w, x, y, z = qpos[:, 3:7].unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    body_v = torch.stack((yaw.cos() * qvel[:, 0] + yaw.sin() * qvel[:, 1],
                          -yaw.sin() * qvel[:, 0] + yaw.cos() * qvel[:, 1], qvel[:, 5]), -1)
    upright = (-state[:, 60]).clamp(0, 1)
    # Reuse the official get-up inference's empty-handed source selection.
    absent = obs["state"][:, -2] < .5 if obs["state"].shape[-1] > 64 else torch.ones(len(state), dtype=torch.bool)
    candidates = absent.nonzero(as_tuple=False).flatten()
    if not len(candidates):
        raise ValueError("Native inference needs object-absent replay samples; increase --samples or choose a native replay rank")
    commands = torch.tensor([[0., 0, 0], [.3, 0, 0], [.5, 0, 0], [0, .3, 0], [0, 0, .4], [0, 0, -.4]])
    latents = []
    for index, velocity in enumerate(commands):
        reward = stand_reward[:, 0] if index == 0 else upright * torch.exp(-((body_v - velocity) / .25).square().sum(-1))
        selected = candidates[reward[candidates].topk(min(1024, len(candidates))).indices]
        embeddings = []
        for part in selected.split(256):
            embeddings.append(bfm.backward_embedding({"state": state[part].to(bfm.device),
                                                      "privileged_state": obs["privileged_state"][part, :463].to(bfm.device)}))
        backward = torch.cat(embeddings)
        selected_reward = reward[selected].to(bfm.device)
        weights = selected_reward * F.softmax(10 * selected_reward, dim=0)
        aggregate = (weights[:, None] * backward).sum(0, keepdim=True)
        if not torch.isfinite(aggregate).all() or aggregate.norm() < 1e-8:
            raise ValueError(f"Replay samples do not support native command {velocity.tolist()}; choose a larger native sample")
        latents.append(bfm.project_z(aggregate)[0].cpu())
    bfm.audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"z": torch.stack(latents), "velocity": commands, "bfm0_checkpoint_hash": bfm.checkpoint_hash,
                "source": str(args.replay_buffer), "seed": args.seed, "samples": args.samples,
                "object_absent_candidates": len(candidates),
                "velocity_frame": "robot heading", "velocity_units": ["m/s", "m/s", "rad/s"],
                "inference": "official reward_wr_inference: project_z(sum(reward*softmax(10*reward)*B))"}, args.output)


def main():
    if "UFO_PLBC_DAGGER_RECORD" in os.environ and (len(sys.argv) < 2 or sys.argv[1] not in (
        "native", "native-evaluate", "evaluate", "dagger",
    )):
        _dagger_worker()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    native = sub.add_parser("native", help="Prepare native BFM0 Stand/Walk latents offline")
    native.add_argument("--bfm0-model-dir", type=Path, required=True)
    native.add_argument("--replay-buffer", type=Path, required=True, help="One official replay rank directory")
    native.add_argument("--output", type=Path, required=True)
    native.add_argument("--samples", type=int, default=20000)
    native.add_argument("--seed", type=int, default=4728)
    native.add_argument("--device", default="cuda")
    native_eval = sub.add_parser("native-evaluate", help="Check Stand/Walk/Turn/Stop without a Student checkpoint")
    native_eval.add_argument("--manifest", type=Path, required=True)
    native_eval.add_argument("--bfm0-model-dir", type=Path, required=True)
    native_eval.add_argument("--native-bank", type=Path, required=True)
    native_eval.add_argument("--output-dir", type=Path, required=True)
    native_eval.add_argument("--device", default="cuda")
    native_eval.add_argument("--max-steps", type=int, default=1000)
    native_eval.add_argument("--save-video", action="store_true")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--bfm0-model-dir", type=Path, required=True)
    evaluate.add_argument("--split", choices=("val", "test"), default="val")
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--max-steps", type=int, default=3000)
    evaluate.add_argument("--save-video", action="store_true")
    evaluate.add_argument("--native-bank", type=Path)
    evaluate.add_argument("--native-checks", action="store_true")
    dagger = sub.add_parser("dagger", help="Training-only original Teacher labels; Student always executes")
    dagger.add_argument("--checkpoint", type=Path, required=True)
    dagger.add_argument("--manifest", type=Path, required=True)
    dagger.add_argument("--bfm0-model-dir", type=Path, required=True)
    dagger.add_argument("--output-dir", type=Path, required=True)
    dagger.add_argument("--round", type=int, choices=(1, 2, 3), required=True)
    dagger.add_argument("--episodes-per-task", type=int, default=5)
    dagger.add_argument("--max-steps", type=int, default=3000)
    dagger.add_argument("--seed", type=int, default=4728)
    dagger.add_argument("--device", default="cuda")
    dagger.add_argument("--gpu-id", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    args = parser.parse_args()
    if args.command == "native":
        prepare_native_bank(args)
    elif args.command == "native-evaluate":
        evaluate_native_bank(args)
    elif args.command == "dagger":
        collect_dagger(args)
    else:
        evaluate_checkpoint(args.checkpoint, args.manifest, args.split, args.output_dir, args.bfm0_model_dir,
                            args.device, args.max_steps, args.save_video, args.native_bank, args.native_checks)


if __name__ == "__main__":
    main()
