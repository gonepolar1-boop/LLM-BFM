"""Non-privileged, direct-z student built around the official I-BFM actor."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


STATE, LAST_ACTION, HISTORY, LATENT, COMMAND = 64, 29, 372, 256, 6
DEPTH_FEATURE, PROPRIO_FEATURE, MEMORY, ACTOR_HIDDEN = 128, 64, 256, 2048


@dataclass
class StudentConfig:
    init_from_teacher: bool = True
    copy_teacher_normalizer: bool = True
    freeze_backbone: bool = True
    train_actor_embeddings: bool = False
    unfreeze_last_policy_blocks: int = 0
    use_depth: bool = True
    use_memory: bool = True
    use_z: bool = True
    use_command: bool = True


class StudentActor(nn.Module):
    """Depth + proprioception + GRU + canonical z/c, with inherited ResidualActor.

    ``depth`` must already follow the repository D435i preprocessing and have
    shape [B,T,1,36,64]. The only base state input accepted here is the legal
    64-dimensional robot observation; the legacy 34 context channels are fixed
    zeros when calling the inherited actor.
    """

    def __init__(
        self,
        config: StudentConfig,
        actor: nn.Module,
        *,
        obs_normalizer: nn.Module | None,
        actor_architecture: Any,
        actor_obs_space: Any,
        normalizer_config: Any | None,
        z_dim: int = LATENT,
        action_dim: int = LAST_ACTION,
    ) -> None:
        super().__init__()
        self.config = config
        self.actor = actor
        self.obs_normalizer = obs_normalizer
        self.actor_architecture = actor_architecture
        self.actor_obs_space = actor_obs_space
        self.normalizer_config = normalizer_config
        self.z_dim, self.action_dim = int(z_dim), int(action_dim)
        self.inheritance_report: dict[str, Any] = {}
        self._validate_actor()

        # Retain the 5x8 spatial map at 36x64 input so the student can use object location cues.
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(), nn.Linear(64 * 5 * 8, DEPTH_FEATURE), nn.LayerNorm(DEPTH_FEATURE), nn.ELU(),
        )
        self.proprio_encoder = nn.Sequential(
            nn.Linear(STATE + LAST_ACTION, 128), nn.ELU(),
            nn.Linear(128, PROPRIO_FEATURE), nn.LayerNorm(PROPRIO_FEATURE), nn.ELU(),
        )
        if config.use_memory:
            self.gru = nn.GRU(DEPTH_FEATURE + PROPRIO_FEATURE, MEMORY, batch_first=True)
            self.memory_projection = None
        else:
            self.gru = None
            self.memory_projection = nn.Sequential(
                nn.Linear(DEPTH_FEATURE + PROPRIO_FEATURE, MEMORY), nn.LayerNorm(MEMORY), nn.ELU(),
            )

        self.condition_adapter = nn.Sequential(
            nn.Linear(MEMORY + LATENT + COMMAND, ACTOR_HIDDEN), nn.LayerNorm(ACTOR_HIDDEN), nn.ELU(),
            nn.Linear(ACTOR_HIDDEN, ACTOR_HIDDEN),
        )
        nn.init.zeros_(self.condition_adapter[-1].weight)
        nn.init.zeros_(self.condition_adapter[-1].bias)
        self.condition_gate = nn.Parameter(torch.ones(()))
        self._configure_trainable_actor()
        self.train(False)

    @classmethod
    def from_teacher(cls, teacher_model: nn.Module, config: StudentConfig | None = None) -> "StudentActor":
        config = config or StudentConfig()
        if not all(hasattr(teacher_model, name) for name in ("_actor", "_obs_normalizer", "cfg", "obs_space")):
            raise TypeError("Expected an official loaded FB/FBcpr Teacher model.")
        actor_arch = teacher_model.cfg.archi.actor
        if config.init_from_teacher:
            actor = copy.deepcopy(teacher_model._actor)
        else:
            from humanoidverse.agents.nn_models import weight_init

            actor = actor_arch.build(teacher_model.obs_space, teacher_model.cfg.archi.z_dim, teacher_model.action_dim)
            actor.apply(weight_init)
        copy_normalizer = config.copy_teacher_normalizer
        normalizer = None
        normalizer_config = None
        if copy_normalizer:
            from humanoidverse.agents.normalizers import ObsNormalizerConfig

            source_config = teacher_model.cfg.obs_normalizer
            actor_keys = ("state", "last_action", "history_actor")
            if not isinstance(source_config.normalizers, dict) or any(
                key not in source_config.normalizers for key in actor_keys
            ):
                raise ValueError("Teacher checkpoint must have keyed normalizers for state, last_action, history_actor.")
            normalizer_config = ObsNormalizerConfig(
                normalizers={key: source_config.normalizers[key] for key in actor_keys},
                allow_mismatching_keys=True,
            )
            normalizer = normalizer_config.build(teacher_model.obs_space)
            for key in actor_keys:
                normalizer._normalizers[key].load_state_dict(
                    teacher_model._obs_normalizer._normalizers[key].state_dict(), strict=True,
                )
        model = cls(
            config, actor, obs_normalizer=normalizer, actor_architecture=actor_arch,
            actor_obs_space=teacher_model.obs_space, normalizer_config=normalizer_config,
            z_dim=teacher_model.cfg.archi.z_dim, action_dim=teacher_model.action_dim,
        )
        total = sum(parameter.numel() for parameter in actor.parameters())
        loaded = total if config.init_from_teacher else 0
        model.inheritance_report = {
            "actor_parameter_numel": total,
            "loaded_actor_parameter_numel": loaded,
            "actor_parameter_coverage": loaded / total if total else 1.0,
            "normalizer_copied": copy_normalizer,
            "privileged_normalizer_in_student": False,
            "backbone_frozen": config.freeze_backbone,
            "scratch_initialization": None if config.init_from_teacher else "official nn_models.weight_init",
        }
        return model

    @classmethod
    def from_teacher_checkpoint(
        cls, checkpoint_dir: str | Path, config: StudentConfig | None = None, *,
        task: str = "carry", device: str | torch.device = "cpu", load_mode: str = "actor_only",
    ) -> "StudentActor":
        from .teacher_query import TeacherQuery

        query = TeacherQuery.from_checkpoint(checkpoint_dir, task=task, device=device, load_mode=load_mode)
        model = cls.from_teacher(query.model, config)
        model.inheritance_report["teacher_load_report"] = query.load_report
        return model

    def checkpoint_state(self) -> dict[str, Any]:
        """Payload to merge into the trainer checkpoint; no Teacher is needed to restore it."""
        from humanoidverse.agents.envs.utils.gym_spaces import space_to_json

        if not hasattr(self.actor_architecture, "model_dump") or self.actor_obs_space is None:
            raise TypeError("Self-contained restore requires the official actor config and observation space.")
        return {
            "model_class": "StudentActor",
            "model": self.state_dict(),
            "model_config": asdict(self.config),
            "actor_architecture": self.actor_architecture.model_dump(),
            "actor_obs_space": space_to_json(self.actor_obs_space),
            "obs_normalizer_config": self.normalizer_config.model_dump() if self.normalizer_config is not None else None,
            "z_dim": self.z_dim,
            "action_dim": self.action_dim,
        }

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | Path, *, device: str | torch.device = "cpu") -> "StudentActor":
        from humanoidverse.agents.envs.utils.gym_spaces import json_to_space
        from humanoidverse.agents.nn_models import ActorArchiConfig, ResidualActorArchiConfig
        from humanoidverse.agents.normalizers import ObsNormalizerConfig

        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        expected = {
            "model_class", "model", "model_config", "actor_architecture", "actor_obs_space",
            "obs_normalizer_config", "z_dim", "action_dim",
        }
        if not expected.issubset(saved) or saved["model_class"] != "StudentActor":
            raise ValueError("Checkpoint must contain the StudentActor checkpoint_state() fields.")
        actor_config = saved["actor_architecture"]
        if actor_config.get("name") == "actor" and actor_config.get("model") == "residual":
            actor_architecture = ActorArchiConfig(**actor_config)
        elif actor_config.get("name") == "residual":
            actor_architecture = ResidualActorArchiConfig(**actor_config)
        else:
            raise ValueError(f"Unsupported checkpoint actor architecture: {actor_config}.")
        actor_obs_space = json_to_space(saved["actor_obs_space"])
        actor = actor_architecture.build(actor_obs_space, int(saved["z_dim"]), int(saved["action_dim"]))
        norm_config = saved["obs_normalizer_config"]
        normalizer_config = ObsNormalizerConfig(**norm_config) if norm_config is not None else None
        normalizer = normalizer_config.build(actor_obs_space) if normalizer_config is not None else None
        model = cls(
            StudentConfig(**saved["model_config"]), actor, obs_normalizer=normalizer,
            actor_architecture=actor_architecture, actor_obs_space=actor_obs_space,
            normalizer_config=normalizer_config, z_dim=saved["z_dim"], action_dim=saved["action_dim"],
        )
        model.load_state_dict(saved["model"], strict=True)
        model.to(device)
        return model.eval()

    def initial_hidden(self, batch_size: int, *, device: torch.device | str | None = None) -> torch.Tensor:
        parameter = next(self.parameters())
        return torch.zeros(batch_size, MEMORY, device=device or parameter.device, dtype=parameter.dtype)

    def forward(
        self, observation: Mapping[str, torch.Tensor], z: torch.Tensor | None, command: torch.Tensor | None,
        *, hidden: torch.Tensor | None = None, reset_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None, return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        state, squeeze_time = self._sequence(observation["state"], STATE, "state")
        batch, steps = state.shape[:2]
        last_action, _ = self._sequence(observation["last_action"], LAST_ACTION, "last_action")
        history, _ = self._sequence(observation["history_actor"], HISTORY, "history_actor")
        if last_action.shape[:2] != (batch, steps) or history.shape[:2] != (batch, steps):
            raise ValueError("last_action and history_actor must match state batch/time dimensions.")

        if self.config.use_depth:
            depth = observation.get("depth")
            if depth is None:
                raise KeyError("StudentConfig.use_depth=True requires observation['depth'].")
            if depth.ndim == 4:
                depth = depth.unsqueeze(1)
            if depth.shape != (batch, steps, 1, 36, 64):
                raise ValueError(f"depth must be [B,T,1,36,64], got {tuple(depth.shape)}.")
            visual = self.depth_encoder(depth.reshape(batch * steps, 1, 36, 64).to(state.dtype))
            visual = visual.reshape(batch, steps, DEPTH_FEATURE)
        else:
            visual = state.new_zeros(batch, steps, DEPTH_FEATURE)
        proprio = self.proprio_encoder(torch.cat((state, last_action), dim=-1))
        step_features = torch.cat((visual, proprio), dim=-1)

        valid = self._mask(valid_mask, batch, steps, state.device, default=True)
        if self.gru is not None:
            memory, final_hidden = self._run_gru(step_features, hidden, reset_mask, valid)
        else:
            memory = self.memory_projection(step_features)
            memory = torch.where(valid.unsqueeze(-1), memory, torch.zeros_like(memory))
            final_hidden = state.new_zeros(batch, MEMORY)

        latent = self._condition(z, batch, steps, LATENT, state)
        if not self.config.use_z:
            latent = torch.zeros_like(latent)
        context = self._condition(command, batch, steps, COMMAND, state)
        if not self.config.use_command:
            context = torch.zeros_like(context)

        core_state = torch.cat((state, state.new_zeros(batch, steps, 34)), dim=-1)
        if not self.config.use_memory:
            history = torch.zeros_like(history)
        core_obs = {"state": core_state, "last_action": last_action, "history_actor": history}
        flat = {key: value.reshape(batch * steps, -1) for key, value in core_obs.items()}
        flat = self._normalize_actor_obs(flat)
        features = self.actor.input_filter(flat)
        flat_z = latent.reshape(batch * steps, LATENT)
        base = torch.cat((self.actor.embed_s(features), self.actor.embed_z(torch.cat((features, flat_z), -1))), -1)
        adapter_input = torch.cat((memory.reshape(batch * steps, MEMORY), flat_z, context.reshape(batch * steps, COMMAND)), -1)
        action = torch.tanh(self.actor.policy(base + self.condition_gate * self.condition_adapter(adapter_input)))
        action = action.reshape(batch, steps, LAST_ACTION)
        action = torch.where(valid.unsqueeze(-1), action, torch.zeros_like(action))
        if squeeze_time:
            action = action[:, 0]
        return (action, final_hidden) if return_hidden else action

    def train(self, mode: bool = True) -> "StudentActor":
        super().train(mode)
        if self.obs_normalizer is not None:
            self.obs_normalizer.eval()
        return self

    def _validate_actor(self) -> None:
        if self.z_dim != LATENT or self.action_dim != LAST_ACTION:
            raise ValueError(f"Expected Teacher z/action 256/29, got {self.z_dim}/{self.action_dim}.")
        if getattr(self.actor.cfg, "model", None) != "residual" or self.actor.cfg.hidden_dim != ACTOR_HIDDEN:
            raise TypeError("This Student requires the 2048-wide official ResidualActor.")
        expected = ["state", "last_action", "history_actor"]
        if list(self.actor.input_filter.cfg.key) != expected or self.actor.input_filter.output_space.shape != (499,):
            raise ValueError("Teacher actor must concatenate state98 + last_action29 + history_actor372.")
        if self.actor.policy[-1].mlp[-1].out_features != LAST_ACTION:
            raise ValueError("Teacher ResidualActor must produce 29 raw actions.")

    def _configure_trainable_actor(self) -> None:
        if not self.config.freeze_backbone:
            self.actor.requires_grad_(True)
            return
        self.actor.requires_grad_(False)
        if self.config.train_actor_embeddings:
            self.actor.embed_s.requires_grad_(True)
            self.actor.embed_z.requires_grad_(True)
        blocks = list(self.actor.policy[:-1])
        count = self.config.unfreeze_last_policy_blocks
        if count > len(blocks):
            raise ValueError(f"Requested {count} actor blocks; only {len(blocks)} exist.")
        for block in blocks[-count:] if count else []:
            block.requires_grad_(True)

    def _normalize_actor_obs(self, observation: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.obs_normalizer is None:
            return observation
        modules = getattr(self.obs_normalizer, "_normalizers", None)
        if modules is None:
            raise TypeError("Expected the keyed observation normalizer saved with the Teacher.")
        return {key: modules[key](value) if key in modules else value for key, value in observation.items()}

    def _run_gru(
        self, inputs: torch.Tensor, hidden: torch.Tensor | None, reset: torch.Tensor | None, valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, steps = inputs.shape[:2]
        state = self.initial_hidden(batch, device=inputs.device) if hidden is None else hidden.to(inputs.device)
        if state.ndim == 3 and state.shape[0] == 1:
            state = state[0]
        if state.shape != (batch, MEMORY):
            raise ValueError(f"hidden must be [B,{MEMORY}], got {tuple(state.shape)}.")
        reset = self._mask(reset, batch, steps, inputs.device, default=False)
        if steps == 0:
            return inputs.new_zeros(batch, 0, MEMORY), state
        if reset[:, 1:].any():
            raise ValueError("An episode reset inside a chunk requires splitting the sequence at that frame.")
        state = torch.where(reset[:, 0, None], torch.zeros_like(state), state)

        lengths = valid.sum(dim=1)
        prefix_mask = torch.arange(steps, device=inputs.device)[None, :] < lengths[:, None]
        if not torch.equal(valid, prefix_mask):
            raise ValueError("valid_mask must be a valid prefix for packed GRU execution.")

        active = lengths > 0
        final_hidden = state.clone()
        if not active.any():
            return inputs.new_zeros(batch, steps, MEMORY), final_hidden

        active_slots = active.nonzero(as_tuple=False).squeeze(-1)
        packed = pack_padded_sequence(
            inputs.index_select(0, active_slots).float(),
            lengths.index_select(0, active_slots).to(device="cpu"),
            batch_first=True,
            enforce_sorted=False,
        )
        # cuDNN RNN autocast can select FP16 on this runtime even in BF16 AMP.
        # Keep recurrent state/gradients FP32; CNN and actor adapters still use BF16.
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            packed_output, updated_hidden = self.gru(packed, state.index_select(0, active_slots).float().unsqueeze(0))
        active_output, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=steps)
        outputs = active_output.new_zeros(batch, steps, MEMORY)
        outputs.index_copy_(0, active_slots, active_output)
        final_hidden.index_copy_(0, active_slots, updated_hidden[0])
        return outputs, final_hidden

    @staticmethod
    def _sequence(value: torch.Tensor, dim: int, name: str) -> tuple[torch.Tensor, bool]:
        if value.ndim == 2:
            value, squeeze_time = value.unsqueeze(1), True
        elif value.ndim == 3:
            squeeze_time = False
        else:
            raise ValueError(f"{name} must be [B,{dim}] or [B,T,{dim}], got {tuple(value.shape)}.")
        if value.shape[-1] != dim:
            raise ValueError(f"{name} has last dimension {value.shape[-1]}, expected {dim}.")
        return value, squeeze_time

    @staticmethod
    def _condition(value: torch.Tensor | None, batch: int, steps: int, dim: int, like: torch.Tensor) -> torch.Tensor:
        if value is None:
            return like.new_zeros(batch, steps, dim)
        if value.ndim == 2:
            if value.shape != (batch, dim):
                raise ValueError(f"condition must be [B,{dim}] or [B,T,{dim}].")
            value = value[:, None].expand(-1, steps, -1)
        if value.shape != (batch, steps, dim):
            raise ValueError(f"condition must be [B,{dim}] or [B,T,{dim}].")
        return value.to(device=like.device, dtype=like.dtype)

    @staticmethod
    def _mask(value: torch.Tensor | None, batch: int, steps: int, device: torch.device, *, default: bool) -> torch.Tensor:
        if value is None:
            return torch.full((batch, steps), default, dtype=torch.bool, device=device)
        if value.ndim == 1:
            value = value[:, None]
        if value.shape != (batch, steps):
            raise ValueError(f"mask must be [B,T]={batch, steps}, got {tuple(value.shape)}.")
        return value.to(device=device, dtype=torch.bool)
