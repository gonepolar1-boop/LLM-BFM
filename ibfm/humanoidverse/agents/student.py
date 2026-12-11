"""Direct-z Student with a frozen official I-BFM Actor and causal GRU memory."""

from __future__ import annotations

from pathlib import Path

import pydantic
import torch
from gymnasium import spaces
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .base import BaseConfig
from .envs.utils.gym_spaces import json_to_space
from .nn_models import ActorArchiConfig, ResidualActor, ResidualActorArchiConfig
from .normalizers import ObsNormalizerConfig


class StudentActorConfig(BaseConfig):
    actor: ActorArchiConfig | ResidualActorArchiConfig = pydantic.Field(discriminator="name")
    obs_normalizer: ObsNormalizerConfig
    use_command: bool = False

    def build(self, obs_space: spaces.Dict) -> StudentActor:
        return StudentActor(obs_space, self)


class StudentActor(nn.Module):
    """Accept a single step [B,...] or a causal sequence [B,T,...].

    Observation keys are depth[1,36,64], state[64], last_action[29],
    history_actor[372]; canonical z is [256]. Command[6] is disabled by default.
    Externally managed hidden is [B,256] (or GRU layout [1,B,256]).
    Returns raw_action[B,29] or [B,T,29], plus next_hidden[B,256].
    """

    def __init__(self, obs_space: spaces.Dict, cfg: StudentActorConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.obs_space = obs_space
        self.use_command = cfg.use_command
        self.actor = cfg.actor.build(obs_space, z_dim=256, action_dim=29)
        actor_keys = ("state", "last_action", "history_actor")
        if not isinstance(self.actor, ResidualActor):
            raise TypeError("Student requires the official ResidualActor.")
        if (
            tuple(self.actor.input_filter.cfg.key) != actor_keys
            or self.actor.input_filter.output_space.shape != (499,)
        ):
            raise ValueError("Actor input must be state98 + last_action29 + history_actor372.")
        self.actor.requires_grad_(False)
        self.obs_normalizer = cfg.obs_normalizer.build(obs_space)
        self.obs_normalizer.requires_grad_(False)
        hidden_dim = self.actor.cfg.hidden_dim

        # Same three-convolution layout as ResidualActor.init_perception().
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(),
            nn.Linear(64 * 5 * 8, 128), nn.LayerNorm(128), nn.ELU(),
        )
        self.proprio_encoder = nn.Sequential(
            nn.Linear(64 + 29, 128), nn.ELU(),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.ELU(),
        )
        self.gru = nn.GRU(input_size=128 + 64, hidden_size=256, batch_first=True)
        self.condition_adapter = nn.Sequential(
            nn.Linear(256 + 256 + 6, hidden_dim), nn.LayerNorm(hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.zeros_(self.condition_adapter[-1].weight)
        nn.init.zeros_(self.condition_adapter[-1].bias)
        self.condition_gate = nn.Parameter(torch.ones(()))
        self.train(False)

    @classmethod
    def from_teacher_checkpoint(
        cls, checkpoint_dir: str | Path, *, use_command: bool = False
    ) -> StudentActor:
        """Initialize from an official agent checkpoint directory, on CPU."""
        from safetensors import safe_open

        from .load_utils import load_model_from_checkpoint_dir

        checkpoint_dir = Path(checkpoint_dir)
        teacher = load_model_from_checkpoint_dir(checkpoint_dir, device="cpu", strict=False)
        if teacher.cfg.archi.z_dim != 256 or teacher.action_dim != 29:
            raise ValueError("Student requires a Teacher with z_dim=256 and action_dim=29.")
        actor_keys = ("state", "last_action", "history_actor")
        obs_space = spaces.Dict({key: teacher.obs_space[key] for key in actor_keys})
        normalizer_config = teacher.cfg.obs_normalizer.model_copy(
            update={
                "normalizers": {key: teacher.cfg.obs_normalizer.normalizers[key] for key in actor_keys},
                "allow_mismatching_keys": True,
            }
        )
        cfg = StudentActorConfig(
            actor=teacher._actor.cfg, obs_normalizer=normalizer_config, use_command=use_command
        )
        student = cfg.build(obs_space)

        # The official loader forces strict=False. Strictly reload only the
        # Actor and its three normalizers; no B/F/Critic is retained by Student.
        modules = [(student.actor, "_actor.")]
        modules += [
            (student.obs_normalizer._normalizers[key], f"_obs_normalizer._normalizers.{key}.")
            for key in student.actor.input_filter.cfg.key
        ]
        with safe_open(str(checkpoint_dir / "model" / "model.safetensors"), framework="pt", device="cpu") as weights:
            keys = weights.keys()
            for module, prefix in modules:
                state_dict = {
                    key[len(prefix):]: weights.get_tensor(key) for key in keys if key.startswith(prefix)
                }
                module.load_state_dict(state_dict, strict=True)
        return student

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> StudentActor:
        """Restore the Student model for inference without loading a Teacher."""
        saved = torch.load(path, map_location="cpu", weights_only=False)
        cfg = StudentActorConfig(**saved["model_config"])
        student = cfg.build(json_to_space(saved["obs_space"]))
        student.load_state_dict(saved["student"], strict=True)
        return student.to(device).eval()

    def forward(
        self,
        observation: dict[str, torch.Tensor],
        z: torch.Tensor,
        command: torch.Tensor | None = None,
        *,
        hidden: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        single_step = observation["state"].ndim == 2
        if single_step:
            observation = {
                key: observation[key].unsqueeze(1)
                for key in ("state", "last_action", "history_actor", "depth")
            }
            z = z.unsqueeze(1)
            if command is not None:
                command = command.unsqueeze(1)
        state, last_action = observation["state"], observation["last_action"]
        batch, steps = state.shape[:2]
        if state.shape != (batch, steps, 64) or z.shape != (batch, steps, 256):
            raise ValueError("State and canonical z must end in 64 and 256, with matching batch/time axes.")
        flat_state = state.reshape(batch * steps, 64)
        flat_action = last_action.reshape(batch * steps, 29)
        flat_z = z.reshape(batch * steps, 256)
        visual = self.depth_encoder(observation["depth"].reshape(batch * steps, 1, 36, 64))
        proprio = self.proprio_encoder(torch.cat((flat_state, flat_action), dim=-1))
        feature = torch.cat((visual, proprio), dim=-1).reshape(batch, steps, 192)
        if hidden is not None and hidden.ndim == 2:
            hidden = hidden.unsqueeze(0)
        hidden = hidden.float() if hidden is not None else None
        # Packed sequences exclude padding from the final causal hidden state.
        with torch.autocast(device_type=feature.device.type, enabled=False):
            if lengths is None:
                memory, next_hidden = self.gru(feature.float(), hidden)
            else:
                packed = pack_padded_sequence(feature.float(), lengths.cpu(), batch_first=True, enforce_sorted=False)
                packed_memory, next_hidden = self.gru(packed, hidden)
                memory, _ = pad_packed_sequence(packed_memory, batch_first=True, total_length=steps)

        actor_observation = {
            "state": torch.cat((flat_state, flat_state.new_zeros(batch * steps, 34)), dim=-1),
            "last_action": flat_action,
            "history_actor": observation["history_actor"].reshape(batch * steps, 372),
        }
        features = self.actor.input_filter(self.obs_normalizer(actor_observation))  # [B*T,499]
        embedding = torch.cat(
            (self.actor.embed_s(features), self.actor.embed_z(torch.cat((features, flat_z), dim=-1))), dim=-1
        )
        if not self.use_command or command is None:
            flat_command = state.new_zeros(batch * steps, 6)
        else:
            flat_command = command.reshape(batch * steps, 6)
        residual = self.condition_adapter(
            torch.cat((memory.reshape(batch * steps, 256), flat_z, flat_command), dim=-1)
        )
        # Frozen policy parameters still pass gradients back to the Adapter.
        action = torch.tanh(self.actor.policy(embedding + self.condition_gate * residual)).reshape(batch, steps, 29)
        return (action[:, 0] if single_step else action), next_hidden[0]

    def train(self, mode: bool = True) -> StudentActor:
        super().train(mode)
        self.actor.eval()
        self.obs_normalizer.eval()
        return self
