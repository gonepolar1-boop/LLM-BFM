from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import torch
from torch.nn import functional as F

from humanoidverse.agents.nn_models import eval_mode
from humanoidverse.agents.spherical import sphere_log_map
from humanoidverse.envs.carry_observations import build_object_context

REPLAY_ACTION_TOLERANCE = 5e-4
REPLAY_PROMPT_TOLERANCE = 5e-4


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_policy(checkpoint_dir: str | Path, device: torch.device):
    """Load the official policy and record its config/weight provenance."""
    from humanoidverse.agents.load_utils import load_model_from_checkpoint_dir

    checkpoint_dir = Path(checkpoint_dir).resolve()
    policy = load_model_from_checkpoint_dir(checkpoint_dir, device=device.type)
    policy.to(device).eval()
    policy.requires_grad_(False)
    model_dir = checkpoint_dir / "model"
    config_path, weights_path = model_dir / "config.json", model_dir / "model.safetensors"
    source_config = json.loads(config_path.read_text(encoding="utf-8"))
    provenance = {
        "checkpoint_path": str(checkpoint_dir),
        "model_name": source_config.get("name", type(policy).__name__),
        "model_version": source_config.get("version", source_config.get("schema_version", "unspecified")),
        "sphere_log_mode": getattr(policy.cfg, "sphere_log_mode", "off"),
        "model_config": source_config,
        "model_config_sha256": _sha256(config_path),
        "model_weights_sha256": _sha256(weights_path),
    }
    return policy, provenance


def frozen_policy_digest(policy) -> str:
    """Hash modules used for the actor and sphere-log prompt."""
    digest = hashlib.sha256()
    for module_name in ("_actor", "_backward_map", "_obs_normalizer"):
        module = getattr(policy, module_name)
        for key, value in sorted(module.state_dict().items()):
            tensor = value.detach().contiguous().cpu()
            digest.update(module_name.encode("utf-8"))
            digest.update(key.encode("utf-8"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(str(tuple(tensor.shape)).encode("ascii"))
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _full_observation(state64, context, privileged_self, history_actor, last_action):
    return {
        "state": torch.cat((state64, context), dim=-1),
        "privileged_state": torch.cat((privileged_self, context), dim=-1),
        "history_actor": history_actor,
        "last_action": last_action,
    }


def _differentiable_normalize(policy, observation):
    """Use the saved normalizer in eval mode without cutting input gradients.

    FBModel._normalize wraps this exact module in no_grad for rollout use. The
    frozen module is called directly here so gradients still reach predicted obs.
    """
    normalizer = policy._obs_normalizer
    with eval_mode(normalizer), torch.enable_grad():
        return normalizer(observation)


def _actor_prompt(policy, normalized_observation, z, *, differentiable: bool):
    if differentiable and getattr(policy.cfg, "sphere_log_mode", "off") in ("actor", "all"):
        # Official FBModel prompt math with its rollout-only no_grad removed.
        current_q = policy._backward_map(normalized_observation)
        return sphere_log_map(current_q, policy.project_z(z))
    return policy.actor_prompt(normalized_observation, z)


def _actor_mean(policy, observation, z, *, differentiable: bool):
    if differentiable:
        normalized = _differentiable_normalize(policy, observation)
        prompt = _actor_prompt(policy, normalized, z, differentiable=True)
        return policy._actor(normalized, prompt, policy.cfg.actor_std).mean.float()
    with torch.no_grad():
        return policy.act(observation, z, mean=True).float()


def _rotation_error(prediction, target):
    from humanoidverse.agents.state_estimator.model import rotation_6d_to_matrix

    relative = rotation_6d_to_matrix(prediction.float()).transpose(-1, -2) @ rotation_6d_to_matrix(target.float())
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    skew = torch.stack((
        relative[..., 2, 1] - relative[..., 1, 2],
        relative[..., 0, 2] - relative[..., 2, 0],
        relative[..., 1, 0] - relative[..., 0, 1],
    ), dim=-1) * 0.5
    return torch.atan2(torch.linalg.vector_norm(skew, dim=-1), cosine)


def _controller_transforms(raw_context, actual_state_context, actual_privileged_context, force_state_contact=None):
    raw_context = raw_context.float()
    actual_state_context = actual_state_context.float()
    actual_privileged_context = actual_privileged_context.float()
    nonempty = raw_context.abs().amax(dim=-1) > 1e-7
    state_for_mask = actual_state_context
    if force_state_contact is not None:
        forced = force_state_contact.to(device=actual_state_context.device, dtype=torch.bool).unsqueeze(-1)
        cleared_contact = torch.where(forced, torch.zeros_like(actual_state_context[..., 18:20]), actual_state_context[..., 18:20])
        state_for_mask = torch.cat((actual_state_context[..., :18], cleared_contact, actual_state_context[..., 20:]), dim=-1)
    state_masked = (state_for_mask.abs().amax(dim=-1) <= 1e-7) & nonempty
    privileged_masked = (actual_privileged_context.abs().amax(dim=-1) <= 1e-7) & nonempty
    raw_target_local = raw_context[..., 0:3] + raw_context[..., 15:18]
    actual_target_local = actual_state_context[..., 0:3] + actual_state_context[..., 15:18]
    lookahead_length = torch.linalg.vector_norm((actual_target_local - raw_target_local)[..., :2], dim=-1)
    lookahead_length = torch.where(state_masked, torch.zeros_like(lookahead_length), lookahead_length)
    return state_masked, privileged_masked, raw_target_local, lookahead_length


def _apply_goal_lookahead(target_delta, lookahead_length):
    xy_norm = torch.linalg.vector_norm(target_delta[..., :2], dim=-1, keepdim=True)
    shifted_xy = target_delta[..., :2] + target_delta[..., :2] / xy_norm.clamp_min(1e-6) * lookahead_length.unsqueeze(-1)
    return torch.cat((shifted_xy, target_delta[..., 2:3]), dim=-1)


def _rebuild_context(prediction, raw_context, actual_state_context, raw_target_local, lookahead_length):
    raw_context = raw_context.float()
    position = prediction["position"].float()
    target_delta = _apply_goal_lookahead(raw_target_local - position, lookahead_length)
    object_observation = torch.cat((
        position,
        prediction["rotation"].float(),
        prediction["linear_vel"].float(),
        prediction["angular_vel"].float(),
        target_delta,
    ), dim=-1)
    logits = prediction["contact"].float()
    probability = torch.sigmoid(logits)
    hard = (logits >= 0.0).to(probability.dtype)
    # Forward matches online threshold; backward uses the sigmoid derivative.
    contact = probability + (hard - probability).detach()
    hand_local = raw_context[..., 20:26].reshape(*raw_context.shape[:-1], 2, 3)
    hand_minus_box = hand_local - position.unsqueeze(-2)
    hand_spatial = torch.cat((hand_local.flatten(start_dim=-2), hand_minus_box.flatten(start_dim=-2)), dim=-1)
    return build_object_context(
        object_observation,
        raw_context[..., 32:33],
        contact,
        hand_spatial,
        actual_state_context[..., 33:34].float(),
        include_hand_spatial=True,
    )


def _state_context_override(context, masked, force_state_contact):
    context = torch.where(masked.unsqueeze(-1), torch.zeros_like(context), context)
    if force_state_contact is not None:
        forced = force_state_contact.to(device=context.device, dtype=torch.bool).unsqueeze(-1)
        forced_contact = torch.where(forced, torch.ones_like(context[..., 18:20]), context[..., 18:20])
        context = torch.cat((context[..., :18], forced_contact, context[..., 20:]), dim=-1)
    return context


def compute_control_losses(policy, prediction: Mapping[str, torch.Tensor], state64, last_action,
                           control: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor],
                           standard_deviation: Mapping[str, torch.Tensor], *, verify_replay=True):
    """Same-z raw-actor loss plus physical navigation geometry in masked phases."""
    state64, last_action = state64.float(), last_action.float()
    raw_context = control["object_context"].float()
    actual_state_context = control["policy_state_context"].float()
    actual_privileged_context = control["policy_privileged_context"].float()
    privileged_self = control["privileged_self"].float()
    history_actor = control["history_actor"].float()
    z = control["actions"]["z"].float()
    stored_action = control["actions"]["raw_action"].float()
    stored_prompt = control["actions"]["actor_prompt"].float()
    force_state_contact = control.get("force_state_contact")
    actual_observation = {
        "state": torch.cat((state64, actual_state_context), dim=-1),
        "privileged_state": torch.cat((privileged_self, actual_privileged_context), dim=-1),
        "history_actor": history_actor,
        "last_action": last_action,
    }
    if verify_replay:
        with torch.no_grad():
            normalized_actual = policy._normalize(actual_observation)
            replay_prompt = policy.actor_prompt(normalized_actual, z).float()
            replay_action = policy._actor(normalized_actual, replay_prompt, policy.cfg.actor_std).mean.float()
            replay_error = (replay_action - stored_action).abs()
            prompt_error = (replay_prompt - stored_prompt).abs()
            replay_max, prompt_max = replay_error.max(), prompt_error.max()
            if float(replay_max) > REPLAY_ACTION_TOLERANCE:
                raise RuntimeError(
                    "Saved actual policy observation + z did not replay actions/raw_action: "
                    f"max_abs_error={float(replay_max):.6g} > {REPLAY_ACTION_TOLERANCE:g}"
                )
            if float(prompt_max) > REPLAY_PROMPT_TOLERANCE:
                raise RuntimeError(
                    "Saved actual policy observation + z did not replay actions/actor_prompt: "
                    f"max_abs_error={float(prompt_max):.6g} > {REPLAY_PROMPT_TOLERANCE:g}"
                )
    else:
        replay_error = stored_action.new_zeros(stored_action.shape)
        replay_max = stored_action.new_zeros(())
        prompt_max = stored_action.new_zeros(())

    state_masked, privileged_masked, raw_target_local, lookahead_length = _controller_transforms(
        raw_context, actual_state_context, actual_privileged_context, force_state_contact
    )
    predicted_context = _rebuild_context(
        prediction, raw_context, actual_state_context, raw_target_local, lookahead_length
    )
    predicted_state_context = _state_context_override(predicted_context, state_masked, force_state_contact)
    predicted_privileged_context = torch.where(
        privileged_masked.unsqueeze(-1), torch.zeros_like(predicted_context), predicted_context
    )
    predicted_observation = {
        "state": torch.cat((state64, predicted_state_context), dim=-1),
        "privileged_state": torch.cat((privileged_self, predicted_privileged_context), dim=-1),
        "history_actor": history_actor,
        "last_action": last_action,
    }
    predicted_action = _actor_mean(policy, predicted_observation, z, differentiable=True)

    reference_context = raw_context.clone()
    reference_context[..., 33:34] = actual_state_context[..., 33:34]
    reference_context[..., 15:18] = _apply_goal_lookahead(
        raw_target_local - raw_context[..., 0:3], lookahead_length
    )
    reference_state_context = _state_context_override(reference_context, state_masked, force_state_contact)
    reference_privileged_context = torch.where(
        privileged_masked.unsqueeze(-1), torch.zeros_like(reference_context), reference_context
    )
    reference_observation = {
        "state": torch.cat((state64, reference_state_context), dim=-1),
        "privileged_state": torch.cat((privileged_self, reference_privileged_context), dim=-1),
        "history_actor": history_actor,
        "last_action": last_action,
    }
    with torch.no_grad():
        reference_action = policy.act(reference_observation, z, mean=True).float()
    action_loss = F.smooth_l1_loss(predicted_action.float(), reference_action.float())

    zero = prediction["position"].float().sum() * 0.0
    selected = state_masked
    if bool(selected.any()):
        position_std = standard_deviation["position"].float().clamp_min(1e-6)
        pos_pred, pos_truth = prediction["position"].float()[selected], target["position"].float()[selected]
        position_loss = F.smooth_l1_loss((pos_pred - pos_truth) / position_std, torch.zeros_like(pos_pred))
        rotation_loss = _rotation_error(
            prediction["rotation"].float()[selected], target["rotation"].float()[selected]
        ).square().mean()
        goal_truth, goal_pred = raw_context[..., 15:18], predicted_context[..., 15:18]
        goal_loss = F.smooth_l1_loss(
            (goal_pred[selected] - goal_truth[selected]) / position_std, torch.zeros_like(goal_pred[selected])
        )
        hand_truth, hand_pred = raw_context[..., 26:32], predicted_context[..., 26:32]
        hand_loss = F.smooth_l1_loss(
            (hand_pred[selected] - hand_truth[selected]) / position_std.repeat(2),
            torch.zeros_like(hand_pred[selected]),
        )
        geometry_loss = position_loss + rotation_loss + goal_loss + hand_loss
    else:
        position_loss = rotation_loss = goal_loss = hand_loss = geometry_loss = zero

    return {
        "action": action_loss,
        "geometry": geometry_loss,
        "geometry_position": position_loss,
        "geometry_rotation": rotation_loss,
        "geometry_goal": goal_loss,
        "geometry_hand_box": hand_loss,
        "replay_mae": replay_error.mean(),
        "replay_max": replay_max,
        "replay_prompt_max": prompt_max,
        "samples": torch.as_tensor(state64.shape[0], device=state64.device, dtype=torch.float32),
        "masked_samples": selected.float().sum(),
        "predicted_action_mae": (predicted_action.float() - reference_action.float()).abs().mean(),
        "replay_verified": bool(verify_replay),
    }


def geometry_measurement_losses(prediction, target, mask, standard_deviation):
    """Pose measurement heads use visible frames; visibility uses every valid frame."""
    visible_mask = mask & (target["visibility"].squeeze(-1) > 0.5)
    zero = prediction["measurement_position"].float().sum() * 0.0
    if bool(visible_mask.any()):
        position_std = standard_deviation["position"].float().clamp_min(1e-6)
        position_pred = prediction["measurement_position"].float()[visible_mask]
        position_target = target["position"].float()[visible_mask]
        position = F.smooth_l1_loss(
            (position_pred - position_target) / position_std, torch.zeros_like(position_pred)
        )
        rotation = _rotation_error(
            prediction["measurement_rotation"].float()[visible_mask], target["rotation"].float()[visible_mask]
        ).square().mean()
    else:
        position = rotation = zero
    if bool(mask.any()):
        visibility = F.binary_cross_entropy_with_logits(
            prediction["measurement_visibility"].float()[mask], target["visibility"].float()[mask]
        )
    else:
        visibility = zero
    return {
        "position": position,
        "rotation": rotation,
        "visibility": visibility,
        "total": position + rotation + visibility,
        "visible_frames": visible_mask.float().sum(),
    }
