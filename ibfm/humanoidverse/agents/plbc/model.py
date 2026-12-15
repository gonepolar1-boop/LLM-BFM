"""Frozen BFM-Zero components and the perceptive PL-BC policy."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from humanoidverse.agents.envs.utils.gym_spaces import json_to_space
from humanoidverse.agents.fb.model import FBModel
from humanoidverse.agents.fb_cpr_aux.model import FBcprAuxModelConfig


_ACTOR_OBSERVATION_DIMS = {"state": 64, "last_action": 29, "history_actor": 372}
_PLBC_LATENT_PROJECTOR = SimpleNamespace(cfg=SimpleNamespace(archi=SimpleNamespace(norm_z=True)))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_sha256(paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(bytes.fromhex(_file_sha256(path)))
    return digest.hexdigest()


def _state_digest(modules: Mapping[str, nn.Module]) -> str:
    digest = hashlib.sha256()
    for module_name, module in modules.items():
        for name, value in sorted(module.state_dict().items()):
            digest.update(f"{module_name}.{name}".encode("utf-8"))
            tensor = value.detach().cpu().contiguous()
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _to_joint_vector(value: Any, joint_names: list[str], name: str) -> torch.Tensor:
    if isinstance(value, Mapping):
        missing = [joint for joint in joint_names if joint not in value]
        if missing:
            raise ValueError(f"{name} is missing joint values for {missing}")
        value = [value[joint] for joint in joint_names]
    result = torch.as_tensor(value, dtype=torch.float32)
    if result.shape != (len(joint_names),):
        raise ValueError(f"{name} must contain {len(joint_names)} values, got shape {tuple(result.shape)}")
    return result


class FrozenBFM0(nn.Module):
    """Load only the official frozen Actor, Backward map, and observation normalizer.

    ``raw_action`` accepts actor observations only. ``backward_embedding`` is a separate,
    no-grad API reserved for offline native-reward bank construction.
    """

    def __init__(self, model_dir: str | Path, device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        config_path = self.model_dir / "config.json"
        kwargs_path = self.model_dir / "init_kwargs.json"
        weights_path = self.model_dir / "model.safetensors"

        self.bfm_config = FBcprAuxModelConfig(**json.loads(config_path.read_text(encoding="utf-8")))
        if self.bfm_config.sphere_log_mode != "off":
            raise ValueError("PL-BC requires an original BFM-Zero checkpoint with sphere_log_mode='off'")
        kwargs = json.loads(kwargs_path.read_text(encoding="utf-8"))
        self.obs_space = json_to_space(kwargs["obs_space"])
        self.action_dim = int(kwargs["action_dim"])
        self.latent_dim = int(self.bfm_config.archi.z_dim)
        if self.action_dim != 29 or self.latent_dim != 256:
            raise ValueError(
                f"Expected the G1 BFM-Zero dimensions action=29, latent=256; "
                f"checkpoint has action={self.action_dim}, latent={self.latent_dim}"
            )

        self.actor = self.bfm_config.archi.actor.build(self.obs_space, self.latent_dim, self.action_dim)
        self.backward = self.bfm_config.archi.b.build(self.obs_space, self.latent_dim)
        self.normalizer = self.bfm_config.obs_normalizer.build(self.obs_space)
        self._validate_actor_observation_contract()

        with safe_open(str(weights_path), framework="pt", device="cpu") as checkpoint:
            checkpoint_keys = tuple(checkpoint.keys())
            for module, prefix in (
                (self.actor, "_actor."),
                (self.backward, "_backward_map."),
                (self.normalizer, "_obs_normalizer."),
            ):
                state = {
                    name.removeprefix(prefix): checkpoint.get_tensor(name)
                    for name in checkpoint_keys
                    if name.startswith(prefix)
                }
                module.load_state_dict(state, strict=True)

        self.actor.to(self.device).eval().requires_grad_(False)
        self.backward.to(self.device).eval().requires_grad_(False)
        self.normalizer.to(self.device).eval().requires_grad_(False)
        self.actor_std = float(self.bfm_config.actor_std)
        self.amp = bool(self.bfm_config.amp)
        self.norm_z = bool(self.bfm_config.archi.norm_z)
        self.amp_dtype = torch.bfloat16
        self.weights_hash = _file_sha256(weights_path)
        self.checkpoint_hash = _checkpoint_sha256((config_path, kwargs_path, weights_path))
        self.train(False)
        self._initial_frozen_digest = self.frozen_digest()
        self._initial_normalizer_digest = self.normalizer_digest()

    def train(self, mode: bool = True) -> "FrozenBFM0":
        # A caller may put the Student in train mode; the BFM0 modules always stay in eval.
        super().train(False)
        return self

    @property
    def cfg(self) -> FBcprAuxModelConfig:
        return self.bfm_config

    @property
    def _actor(self) -> nn.Module:
        return self.actor

    @property
    def _backward_map(self) -> nn.Module:
        return self.backward

    @property
    def _obs_normalizer(self) -> nn.Module:
        return self.normalizer

    def _normalize(self, observation: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        return FBModel._normalize(self, observation)

    def actor_prompt(self, normalized_obs: Mapping[str, torch.Tensor], z: torch.Tensor) -> torch.Tensor:
        return FBModel.actor_prompt(self, normalized_obs, z)

    def _official_context(self) -> SimpleNamespace:
        # FBModel's public helpers require a device_type string for autocast. Keep the
        # wrapper's public device as torch.device and adapt only for these unbound calls.
        return SimpleNamespace(
            cfg=self.bfm_config,
            device=self.device.type,
            amp_dtype=self.amp_dtype,
            _actor=self.actor,
            _backward_map=self.backward,
            _obs_normalizer=self.normalizer,
            _normalize=self._normalize,
            actor_prompt=self.actor_prompt,
            project_z=self.project_z,
        )

    def _validate_actor_observation_contract(self) -> None:
        input_filter = getattr(self.actor, "input_filter", None)
        filter_config = getattr(input_filter, "cfg", None)
        required = getattr(filter_config, "key", None)
        if required is None:
            return
        required_keys = [required] if isinstance(required, str) else list(required)
        allowed = set(_ACTOR_OBSERVATION_DIMS)
        unexpected = sorted(set(required_keys) - allowed)
        if unexpected:
            raise ValueError(
                "The BFM0 Actor requires observations outside the non-privileged PL-BC contract: "
                f"{unexpected}"
            )

    def _prepare_actor_observation(self, observation: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        if not isinstance(observation, Mapping):
            raise TypeError("BFM0 actor observations must be a dict with state, last_action, and history_actor")
        expected = set(_ACTOR_OBSERVATION_DIMS)
        actual = set(observation)
        if actual != expected:
            missing, unexpected = sorted(expected - actual), sorted(actual - expected)
            raise ValueError(f"Expected only actor keys {sorted(expected)}; missing={missing}, unexpected={unexpected}")

        prepared: dict[str, torch.Tensor] = {}
        for name, width in _ACTOR_OBSERVATION_DIMS.items():
            # Clone inside inference_mode(False) callers so inference tensors can still feed
            # a differentiable Actor computation without being saved for backward.
            tensor = torch.as_tensor(observation[name], device=self.device, dtype=torch.float32).clone()
            if tensor.ndim != 2 or tensor.shape[-1] != width:
                raise ValueError(f"{name} must have shape [B,{width}], got {tuple(tensor.shape)}")
            prepared[name] = tensor
        return prepared

    def project_z(self, z: torch.Tensor) -> torch.Tensor:
        """Apply the official FBModel radius projection (sqrt(z_dim))."""
        return FBModel.project_z(self, z)

    def raw_action(self, observation: Mapping[str, Any], z: torch.Tensor) -> torch.Tensor:
        """Return the frozen Actor mean [B,29], differentiable with respect to ``z``.

        The caller supplies a latent already projected with :meth:`project_z`, matching
        the official FBModel.actor interface, which consumes z without changing it.
        """
        with torch.inference_mode(False), torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp
        ):
            actor_observation = self._prepare_actor_observation(observation)
            latent = torch.as_tensor(z, device=self.device, dtype=torch.float32)
            normalized = self._normalize(actor_observation)
            prompt = self.actor_prompt(normalized, latent)
            return self._actor(normalized, prompt, self.actor_std).mean.float()

    def backward_embedding(self, observation: Mapping[str, Any]) -> torch.Tensor:
        """Return raw official Backward embeddings under no-grad for offline native banks only.

        This intentionally does not project the vectors: official reward inference weights
        and sums Backward embeddings first, then calls ``project_z`` on the aggregate.
        Never call this from interaction inference.
        """
        with torch.inference_mode(False), torch.no_grad():
            full_observation = {
                key: torch.as_tensor(value, device=self.device, dtype=torch.float32).clone()
                for key, value in observation.items()
            }
            return FBModel.backward_map(self._official_context(), full_observation).float()

    def normalizer_digest(self) -> str:
        return _state_digest({"normalizer": self.normalizer})

    def frozen_digest(self) -> str:
        return _state_digest({"actor": self.actor, "backward": self.backward, "normalizer": self.normalizer})

    def compare_official_path(
        self,
        observation: Mapping[str, Any],
        z: torch.Tensor,
        atol: float = 1e-6,
        rtol: float = 1e-5,
    ) -> dict[str, Any]:
        """Compare the differentiable path with the official no-grad Actor inference path."""
        with torch.inference_mode(False):
            prepared = self._prepare_actor_observation(observation)
            latent = self.project_z(torch.as_tensor(z, device=self.device, dtype=torch.float32).clone())
            with torch.no_grad():
                official = FBModel.actor(self._official_context(), prepared, latent, self.actor_std).mean.float()
            differentiable = self.raw_action(prepared, latent)
        max_abs_error = float((official - differentiable).abs().max().detach().cpu())
        return {
            "allclose": bool(torch.allclose(official, differentiable, atol=atol, rtol=rtol)),
            "max_abs_error": max_abs_error,
            "atol": float(atol),
            "rtol": float(rtol),
        }

    def audit(
        self,
        observation: Mapping[str, Any] | None = None,
        z: torch.Tensor | None = None,
        atol: float = 1e-6,
        rtol: float = 1e-5,
    ) -> dict[str, Any]:
        modules = {"actor": self.actor, "backward": self.backward, "normalizer": self.normalizer}
        parameters = [parameter for module in modules.values() for parameter in module.parameters()]
        current_frozen_digest = self.frozen_digest()
        current_normalizer_digest = self.normalizer_digest()
        result: dict[str, Any] = {
            "checkpoint_hash": self.checkpoint_hash,
            "weights_hash": self.weights_hash,
            "initial_frozen_digest": self._initial_frozen_digest,
            "frozen_digest": current_frozen_digest,
            "frozen_unchanged": current_frozen_digest == self._initial_frozen_digest,
            "initial_normalizer_digest": self._initial_normalizer_digest,
            "normalizer_digest": current_normalizer_digest,
            "normalizer_unchanged": current_normalizer_digest == self._initial_normalizer_digest,
            "all_eval": all(not module.training for module in modules.values()),
            "all_frozen": all(not parameter.requires_grad for parameter in parameters),
            "amp_configured": self.amp,
            "actor_forward_precision": "BF16 autocast when enabled by checkpoint; otherwise FP32",
            "actor_observation_keys": list(_ACTOR_OBSERVATION_DIMS),
        }
        failed = [
            name for name in ("frozen_unchanged", "normalizer_unchanged", "all_eval", "all_frozen")
            if not result[name]
        ]
        if failed:
            raise RuntimeError(f"Frozen BFM0 audit failed: {', '.join(failed)}")
        if (observation is None) != (z is None):
            raise ValueError("Pass both observation and z to include the numerical path comparison")
        if observation is not None and z is not None:
            result["official_path"] = self.compare_official_path(observation, z, atol=atol, rtol=rtol)
        return result


class ActionMapping(nn.Module):
    """Map BFM0 normalized actions to the exact clipped physical joint targets."""

    def __init__(self, spec: Mapping[str, Any], device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.joint_names = [str(name) for name in spec["joint_names"]]
        if len(self.joint_names) != 29:
            raise ValueError(f"Expected 29 action joints, got {len(self.joint_names)}")
        count = len(self.joint_names)
        defaults = _to_joint_vector(spec["defaults"], self.joint_names, "defaults")
        target_scale = _to_joint_vector(spec["target_scale"], self.joint_names, "target_scale")
        kp = _to_joint_vector(spec["kp"], self.joint_names, "kp")
        kd = _to_joint_vector(spec["kd"], self.joint_names, "kd")
        effort = _to_joint_vector(spec["effort"], self.joint_names, "effort")
        limits_value = spec["limits"]
        if isinstance(limits_value, Mapping):
            limits_value = [limits_value[joint] for joint in self.joint_names]
        limits = torch.as_tensor(limits_value, dtype=torch.float32)
        if limits.shape != (count, 2):
            raise ValueError(f"limits must have shape [{count},2], got {tuple(limits.shape)}")
        if torch.any(limits[:, 0] > limits[:, 1]):
            raise ValueError("Every joint's lower limit must be <= its upper limit")

        self.normalize_action_to = float(spec["normalize_action_to"])
        self.action_clip = float(spec["action_clip"])
        if self.normalize_action_to <= 0 or self.action_clip <= 0:
            raise ValueError("normalize_action_to and action_clip must be positive")
        self.register_buffer("defaults", defaults)
        self.register_buffer("target_scale", target_scale)
        self.register_buffer("limits", limits)
        self.register_buffer("kp", kp)
        self.register_buffer("kd", kd)
        self.register_buffer("effort", effort)
        self.register_buffer("_normalize_action_to", torch.tensor(self.normalize_action_to, dtype=torch.float32))
        self.register_buffer("_action_clip", torch.tensor(self.action_clip, dtype=torch.float32))
        self.config = {
            "joint_names": list(self.joint_names),
            "defaults": defaults.tolist(),
            "target_scale": target_scale.tolist(),
            "limits": limits.tolist(),
            "kp": kp.tolist(),
            "kd": kd.tolist(),
            "effort": effort.tolist(),
            "normalize_action_to": self.normalize_action_to,
            "action_clip": self.action_clip,
        }
        self.to(device)

    def current_action(self, raw: torch.Tensor) -> torch.Tensor:
        scaled = raw * self._normalize_action_to
        return torch.clamp(scaled, min=-self._action_clip, max=self._action_clip)

    def forward(self, raw: torch.Tensor, straight_through: bool = False) -> torch.Tensor:
        if raw.shape[-1] != len(self.joint_names):
            raise ValueError(f"raw action must end in {len(self.joint_names)}, got {tuple(raw.shape)}")
        scaled = raw * self._normalize_action_to
        clipped_action = torch.clamp(scaled, min=-self._action_clip, max=self._action_clip)
        action = scaled + (clipped_action - scaled).detach() if straight_through else clipped_action
        unclipped_target = self.defaults + action * self.target_scale
        target = torch.maximum(torch.minimum(unclipped_target, self.limits[:, 1]), self.limits[:, 0])
        if straight_through:
            target = unclipped_target + (target - unclipped_target).detach()
        return target


class PerceptiveLatentPolicy(nn.Module):
    """Depth/proprio/command GRU policy producing official-radius BFM0 latents."""

    def __init__(self, command_dim: int = 6) -> None:
        super().__init__()
        if command_dim <= 0:
            raise ValueError("command_dim must be positive")
        self.command_dim = int(command_dim)
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(32 * 5 * 8, 128),
            nn.ReLU(),
        )
        self.proprio_encoder = nn.Sequential(
            nn.Linear(93, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.command_encoder = nn.Sequential(
            nn.Linear(self.command_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )
        self.gru = nn.GRU(input_size=320, hidden_size=256, num_layers=1, batch_first=True)
        self.latent_head = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
        )
        self.config = {"command_dim": self.command_dim}
        self.metadata = {
            "name": "PerceptiveLatentPolicy",
            "depth_shape": [1, 36, 64],
            "depth_embedding_dim": 128,
            "proprio_dim": 93,
            "proprio_embedding_dim": 128,
            "command_embedding_dim": 64,
            "gru_input_dim": 320,
            "gru_hidden_dim": 256,
            "latent_dim": 256,
            "latent_radius": 16.0,
        }

    @staticmethod
    def project_z(z: torch.Tensor) -> torch.Tensor:
        return FBModel.project_z(_PLBC_LATENT_PROJECTOR, z)

    def forward(
        self,
        depth: torch.Tensor,
        proprio: torch.Tensor,
        command: torch.Tensor,
        hidden: torch.Tensor | None = None,
        lengths: torch.Tensor | list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        single_step = depth.ndim == 4
        if single_step:
            depth = depth.unsqueeze(1)
        if depth.ndim != 5 or tuple(depth.shape[2:]) != (1, 36, 64):
            raise ValueError(f"depth must have shape [B,T,1,36,64] or [B,1,36,64], got {tuple(depth.shape)}")
        batch_size, time_steps = depth.shape[:2]
        if proprio.ndim == 2:
            proprio = proprio.unsqueeze(1)
        if command.ndim == 2:
            command = command.unsqueeze(1)
        if proprio.shape != (batch_size, time_steps, 93):
            raise ValueError(f"proprio must have shape [B,T,93], got {tuple(proprio.shape)}")
        if command.shape != (batch_size, time_steps, self.command_dim):
            raise ValueError(
                f"command must have shape [B,T,{self.command_dim}], got {tuple(command.shape)}"
            )

        depth_features = self.depth_encoder(depth.reshape(batch_size * time_steps, 1, 36, 64).float())
        proprio_features = self.proprio_encoder(proprio.reshape(batch_size * time_steps, 93).float())
        command_features = self.command_encoder(
            command.reshape(batch_size * time_steps, self.command_dim).float()
        )
        features = torch.cat(
            (
                depth_features.reshape(batch_size, time_steps, 128),
                proprio_features.reshape(batch_size, time_steps, 128),
                command_features.reshape(batch_size, time_steps, 64),
            ),
            dim=-1,
        )

        if hidden is None:
            initial_hidden = features.new_zeros((1, batch_size, 256))
        else:
            if hidden.ndim == 2:
                hidden = hidden.unsqueeze(0)
            initial_hidden = hidden.to(device=features.device, dtype=features.dtype)

        if lengths is None:
            valid_lengths = torch.full((batch_size,), time_steps, device=features.device, dtype=torch.long)
        else:
            valid_lengths = torch.as_tensor(lengths, device=features.device, dtype=torch.long).reshape(-1)
            if valid_lengths.numel() == 1 and batch_size > 1:
                valid_lengths = valid_lengths.expand(batch_size)
            if torch.any(valid_lengths < 0) or torch.any(valid_lengths > time_steps):
                raise ValueError(f"lengths values must be in [0,{time_steps}]")

        valid_rows = torch.nonzero(valid_lengths > 0, as_tuple=False).squeeze(-1)
        recurrent = features.new_zeros((batch_size, time_steps, 256))
        next_hidden = initial_hidden.clone()
        if valid_rows.numel():
            row_lengths = valid_lengths.index_select(0, valid_rows)
            packed = pack_padded_sequence(
                features.index_select(0, valid_rows),
                row_lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_output, row_hidden = self.gru(packed, initial_hidden.index_select(1, valid_rows))
            row_output, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=time_steps)
            recurrent.index_copy_(0, valid_rows, row_output)
            next_hidden.index_copy_(1, valid_rows, row_hidden)

        latent = self.project_z(self.latent_head(recurrent))
        valid_time = torch.arange(time_steps, device=features.device).unsqueeze(0) < valid_lengths.unsqueeze(1)
        latent = latent.masked_fill(~valid_time.unsqueeze(-1), 0.0)
        if single_step:
            latent = latent[:, 0]
        return latent, next_hidden
