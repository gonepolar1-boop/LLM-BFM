"""Single-step, direct-z Student with the frozen official I-BFM Actor."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from .nn_models import ResidualActor

if TYPE_CHECKING:
    from .fb.model import FBModel


class StudentActor(nn.Module):
    """Inputs: depth[B,1,36,64], state[B,64], last_action[B,29], history_actor[B,372].

    Canonical z is [B,256]; optional command is [B,6] and disabled by default.
    Hidden is externally managed [B,256] (or internal GRU layout [1,B,256]).
    Returns raw_action[B,29] and next_hidden[B,256].
    """

    def __init__(self, teacher: FBModel, *, use_command: bool = False) -> None:
        super().__init__()
        actor_keys = ("state", "last_action", "history_actor")
        if not isinstance(teacher._actor, ResidualActor):
            raise TypeError("Student requires the official ResidualActor.")
        if teacher.cfg.archi.z_dim != 256 or teacher.action_dim != 29:
            raise ValueError("Student requires a Teacher with z_dim=256 and action_dim=29.")
        if (
            tuple(teacher._actor.input_filter.cfg.key) != actor_keys
            or teacher._actor.input_filter.output_space.shape != (499,)
        ):
            raise ValueError("Teacher Actor input must be state98 + last_action29 + history_actor372.")

        self.actor = copy.deepcopy(teacher._actor)
        self.actor.requires_grad_(False)
        self.use_command = use_command
        hidden_dim = self.actor.cfg.hidden_dim

        # Retain only the official normalizers used by the Actor.
        normalizer_config = teacher.cfg.obs_normalizer.model_copy(
            update={
                "normalizers": {key: teacher.cfg.obs_normalizer.normalizers[key] for key in actor_keys},
                "allow_mismatching_keys": True,
            }
        )
        self.obs_normalizer = normalizer_config.build(teacher.obs_space)
        for key in actor_keys:
            self.obs_normalizer._normalizers[key].load_state_dict(
                teacher._obs_normalizer._normalizers[key].state_dict(), strict=True
            )
        self.obs_normalizer.requires_grad_(False)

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
        self.to(next(self.actor.parameters()).device)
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
        student = cls(teacher, use_command=use_command)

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

    def forward(
        self,
        observation: dict[str, torch.Tensor],
        z: torch.Tensor,
        command: torch.Tensor | None = None,
        *,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = observation["state"]
        last_action = observation["last_action"]
        batch = state.shape[0]
        if state.shape != (batch, 64) or z.shape != (batch, 256):
            raise ValueError("Single-step state and canonical z must be [B,64] and [B,256].")

        visual = self.depth_encoder(observation["depth"])  # [B,128]; depth is already preprocessed.
        proprio = self.proprio_encoder(torch.cat((state, last_action), dim=-1))  # [B,64]
        if hidden is not None and hidden.ndim == 2:
            hidden = hidden.unsqueeze(0)  # [1,B,256]
        feature = torch.cat((visual, proprio), dim=-1).unsqueeze(1)  # [B,1,192]
        # Match the legacy recurrent precision even when the caller uses AMP.
        with torch.autocast(device_type=feature.device.type, enabled=False):
            memory, next_hidden = self.gru(feature.float(), hidden.float() if hidden is not None else None)
        memory = memory[:, 0]  # [B,256]

        # The fixed object placeholder must precede the Teacher normalization.
        actor_observation = {
            "state": torch.cat((state, state.new_zeros(batch, 34)), dim=-1),  # [B,98]
            "last_action": last_action,
            "history_actor": observation["history_actor"],
        }
        features = self.actor.input_filter(self.obs_normalizer(actor_observation))  # [B,499]
        embedding = torch.cat(
            (self.actor.embed_s(features), self.actor.embed_z(torch.cat((features, z), dim=-1))), dim=-1
        )  # [B,hidden_dim]; canonical z enters embed_z directly.
        if not self.use_command or command is None:
            command = state.new_zeros(batch, 6)
        residual = self.condition_adapter(torch.cat((memory, z, command), dim=-1))  # [B,hidden_dim]
        # Frozen policy parameters still pass gradients back to the Adapter.
        raw_action = torch.tanh(self.actor.policy(embedding + self.condition_gate * residual))  # [B,29]
        return raw_action, next_hidden[0]

    def train(self, mode: bool = True) -> StudentActor:
        super().train(mode)
        self.actor.eval()
        self.obs_normalizer.eval()
        return self
