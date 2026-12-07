"""Object-context substitution and physical scoring in the original task loops."""
from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from humanoidverse.agents.buffers.object_state import ObjectStateSuccess, depth_m_to_uint16
from humanoidverse.agents.buffers.object_state_dataset import ProprioceptionFeatures, preprocess_depth
from humanoidverse.agents.state_estimator.model import ObjectStateEstimatorConfig, rotation_6d_to_matrix
from humanoidverse.envs.carry_observations import (
    build_object_context, compute_hand_contact_points, compute_hand_spatial_observation,
)


class ObjectStateEvaluation:
    def __init__(self, model, observer, renderer, scene_option, robot_training, task, goal_geom_id):
        self.model, self.observer = model, observer
        self.renderer, self.scene_option, self.goal_geom_id = renderer, scene_option, goal_geom_id
        self.task = task
        self.scope = os.environ.get("UFO_ESTIMATOR_SCOPE", "policy")
        self.checkpoint_path = os.environ.get("UFO_STATE_ESTIMATOR", "")
        self.estimator = None
        self.hidden, self.last_time, self.prediction = None, None, None
        self.base_id = model.body(robot_training.robot.base_body).id
        self.box_id = model.body("sim2sim_carry_box").id
        self.box_joint = model.joint("sim2sim_carry_box_joint")
        self.qpos_address = self.box_joint.qposadr[0]
        self.qvel_address = self.box_joint.dofadr[0]
        self.addresses = [model.joint(n).qposadr[0] for n in robot_training.robot.control_joint_names]
        self.vel_addresses = [model.joint(n).dofadr[0] for n in robot_training.robot.control_joint_names]
        self.hand_ids = [model.body(n).id for n in robot_training.robot.hands]
        self.shadow = mujoco.MjData(model)
        self.tracker = ObjectStateSuccess(task, int(os.environ.get("UFO_EVAL_POST_SUCCESS_STEPS", "100")))
        self.ever_success = False
        self.steps = 0
        self.action_count, self.action_absolute = 0, 0.0
        self.counterfactual_observations, self.counterfactual_latents, self.counterfactual_actions = [], [], []
        self.position_squared, self.position_count = 0.0, 0
        self.oracle_context = None
        self.collecting = os.environ.get("UFO_COLLECT_OBJECT_STATE", "0") == "1"
        self.teacher_probability = float(os.environ.get("UFO_OBJECT_TEACHER_PROB", "0"))
        self.teacher_rng = np.random.default_rng(int(os.environ.get("SCENE_SEED", "4728")))
        self.teacher_block = -1
        self.teacher_controls = False
        if self.checkpoint_path:
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            config = checkpoint["config"]
            self.estimator = ObjectStateEstimatorConfig(**config["model"]).build(checkpoint["normalization"]).eval()
            self.estimator.load_state_dict(checkpoint["model"])
            features = config.get("features", {})
            self.features = ProprioceptionFeatures(features.get("fk_features", False), features.get("robot_config"))
            if "xml_sha256" in features and self.features.metadata["xml_sha256"] != features["xml_sha256"]:
                raise ValueError("Estimator FK robot XML differs from the training model.")
            self.depth_validity = features.get("depth_validity", False)
            self.checkpoint_epoch = checkpoint["epoch"]
            self.geometry = None
            if config["model"].get("geometry_measurement", False):
                from humanoidverse.agents.state_estimator.geometry import GeometryFeatures
                self.geometry = GeometryFeatures(features.get("robot_config"))

    def reset(self):
        self.hidden, self.last_time, self.prediction = None, None, None
        self.tracker.reset_success()

    @torch.no_grad()
    def predict(self, data, last_action):
        if self.estimator is None:
            return
        if self.last_time == float(data.time):
            return
        if self.last_time is not None and data.time < self.last_time:
            self.reset()
        from humanoidverse.carry_goal_sim2sim import _render_d435i, _world_body_velocity

        rotation = data.xmat[self.base_id].reshape(3, 3)
        _, angular = _world_body_velocity(self.model, data, self.base_id)
        state = np.concatenate((
            data.qpos[self.addresses] - self.observer.default_dof_pos.cpu().numpy()[0],
            data.qvel[self.vel_addresses],
            rotation.T @ np.array((0., 0., -1.)),
            0.25 * (rotation.T @ angular),
        )).astype(np.float32)
        _, depth, visibility = _render_d435i(
            self.renderer, data, render_rgb=False, goal_geom_id=self.goal_geom_id,
            scene_option=self.scene_option,
            box_geom_id=self.model.geom("sim2sim_carry_box_geom").id if self.collecting else None,
        )
        self.depth_m, self.visibility = depth, visibility
        # Match recorded uint16 millimeters before shared training preprocessing.
        depth_mm = depth_m_to_uint16(depth)
        depth_input = preprocess_depth(depth_mm.astype(np.float32) / 1000., depth_validity=self.depth_validity)[None]
        proprio = torch.from_numpy(self.features(state, np.asarray(last_action, dtype=np.float32)))[None]
        geometry = None if self.geometry is None else torch.from_numpy(
            self.geometry.from_state_depth(state[None], depth_mm[None])
        )
        if geometry is None:
            output, self.hidden = self.estimator(depth_input, proprio, self.hidden)
        else:
            output, self.hidden = self.estimator(depth_input, proprio, self.hidden, geometry=geometry)
        self.prediction = {key: value[0].float().numpy() for key, value in output.items()}
        self.position = data.xpos[self.base_id] + rotation @ self.prediction["position"]
        self.rotation = rotation @ rotation_6d_to_matrix(output["rotation"])[0].numpy()
        self.contact = (self.prediction["contact"] >= 0).astype(np.float32)
        self.last_time = float(data.time)
        self.shadow.qpos[:] = data.qpos
        self.shadow.qvel[:] = data.qvel
        self.shadow.qpos[self.qpos_address:self.qpos_address + 3] = self.position
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, self.rotation.reshape(9))
        self.shadow.qpos[self.qpos_address + 3:self.qpos_address + 7] = quaternion
        angular_world = rotation @ self.prediction["angular_vel"]
        # mj_objectVelocity(BODY) reports COM velocity; free-joint translation is at the body origin.
        com_offset = self.rotation @ self.model.body_ipos[self.box_id]
        self.shadow.qvel[self.qvel_address:self.qvel_address + 3] = (
            rotation @ self.prediction["linear_vel"] - np.cross(angular_world, com_offset)
        )
        self.shadow.qvel[self.qvel_address + 3:self.qvel_address + 6] = self.rotation.T @ angular_world
        self.shadow.time = data.time
        mujoco.mj_forward(self.model, self.shadow)

    def replace_observation(self, observation, data, goal, last_action):
        self.oracle_context = observation["state"][:, 64:].clone()
        block = self.steps // 50
        if block != self.teacher_block:
            self.teacher_controls = self.teacher_rng.random() < self.teacher_probability
            self.teacher_block = block
        if self.estimator is None:
            return observation
        self.predict(data, last_action)
        device = observation["state"].device
        tensor = lambda x: torch.as_tensor(np.asarray(x).copy(), dtype=torch.float32, device=device)
        base_quat = tensor(np.roll(data.xquat[self.base_id], -1))[None]
        hand_points = compute_hand_contact_points(
            tensor(data.xpos[self.hand_ids])[None],
            tensor(np.roll(data.xquat[self.hand_ids], -1, axis=-1))[None],
            self.observer.hand_contact_offsets,
        )
        relative_goal = data.xmat[self.base_id].reshape(3, 3).T @ (goal - self.position)
        object_observation = tensor(np.concatenate((
            self.prediction["position"], self.prediction["rotation"],
            self.prediction["linear_vel"], self.prediction["angular_vel"], relative_goal,
        )))[None]
        context = build_object_context(
            object_observation, torch.ones(1, 1, device=device),
            tensor(self.contact)[None],
            compute_hand_spatial_observation(
                tensor(data.xpos[self.base_id])[None], base_quat, hand_points, tensor(self.position)[None],
            ),
            include_hand_spatial=self.observer.include_hand_spatial,
        )
        self.estimated_context = context.clone()
        self.position_squared += float((context[0, :3] - self.oracle_context[0, :3]).square().sum())
        self.position_count += 1
        applied_context = self.oracle_context if self.teacher_controls else context
        observation["state"] = torch.cat((observation["state"][:, :64], applied_context), dim=-1)
        return observation

    def restore_recording_labels(self, observation):
        # The recorder owns these cloned tensors; actual policy inputs stay estimated.
        observation["state"][:, 64:] = self.oracle_context
        observation["privileged_state"][:, 463:] = self.oracle_context

    def controller_inputs(self, function, data, last_action, **kwargs):
        self.truth_metrics = function(self.model, data, **kwargs)
        if self.estimator is None or self.scope == "policy" or self.teacher_controls:
            return self.truth_metrics
        self.predict(data, last_action)
        return function(self.model, self.shadow, **{**kwargs, "contact": self.contact})

    def box_position(self, data):
        if self.estimator is not None and self.scope == "full" and not self.teacher_controls:
            return self.position
        return data.qpos[self.qpos_address:self.qpos_address + 3]

    @torch.no_grad()
    def compare_action(self, policy, observation, latent, raw_action):
        if self.estimator is None or self.collecting:
            return
        # Counterfactual on the same robot state/z, retaining controller's changed channels.
        oracle = {key: value.clone() for key, value in observation.items()}
        for key, offset in (("state", 64), ("privileged_state", 463)):
            if key in oracle:
                context = oracle[key][:, offset:]
                changed = ~torch.isclose(context, self.estimated_context, rtol=1e-5, atol=1e-6)
                oracle[key][:, offset:] = torch.where(changed, context, self.oracle_context)
        # The frozen policy is stateless: batch diagnostics after rollout rather than
        # making an extra policy call in every physics control period.
        self.counterfactual_policy = policy
        self.counterfactual_observations.append({key: value.detach().cpu() for key, value in oracle.items()})
        self.counterfactual_latents.append(latent.detach().cpu().reshape(1, -1).clone())
        self.counterfactual_actions.append(np.asarray(raw_action).copy())

    def update_score(self, truth_metrics, controller, goal_height):
        self.tracker.update_success(truth_metrics, controller, goal_height=goal_height)
        self.ever_success |= self.tracker.success
        self.steps += 1
        return self.tracker.post_success_complete

    @torch.no_grad()
    def finish(self, summary_path):
        if self.counterfactual_observations:
            policy = self.counterfactual_policy
            device = next(policy.parameters()).device
            for start in range(0, len(self.counterfactual_observations), 128):
                selection = self.counterfactual_observations[start:start + 128]
                observation = {key: torch.cat([row[key] for row in selection]).to(device) for key in selection[0]}
                latent = torch.cat(self.counterfactual_latents[start:start + 128]).to(device)
                reference = policy.act(observation, latent, mean=True).cpu().numpy()
                actions = np.stack(self.counterfactual_actions[start:start + 128])
                self.action_absolute += float(np.abs(actions - reference).sum())
                self.action_count += reference.size
        output = {
            "evaluation_version": 2,
            "dynamics_sync": "mj_forward on live and shadow at control boundaries",
            "teacher_probability": self.teacher_probability,
            "task": self.task, "scope": "oracle" if self.estimator is None else self.scope,
            "estimator_checkpoint": self.checkpoint_path,
            "estimator_epoch": getattr(self, "checkpoint_epoch", None),
            "steps": self.steps, "physical_success_ever": self.ever_success,
            "physical_success_final": self.tracker.success,
            "post_success_complete": self.tracker.post_success_complete,
            "online_position_coordinate_rmse_m": (self.position_squared / (3 * self.position_count)) ** 0.5 if self.position_count else None,
            "same_z_counterfactual_action_mae": self.action_absolute / self.action_count if self.action_count else None,
            "action_diagnostic": "Oracle context at identical z; elementwise controller overrides retained. Batched after rollout; diagnostic only, not an oracle-controller rollout.",
            "robot_state_source": "Original task robot proprioception/FK/base state; object contexts estimated in policy/full modes.",
            "seed": os.environ.get("SCENE_SEED"), "scene_dir": os.environ.get("SCENE_DIR"),
        }
        path = Path(os.environ["UFO_EVAL_RESULT"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(output, indent=2) + "\n")
        temporary.replace(path)
