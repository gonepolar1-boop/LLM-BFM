import json
from pathlib import Path

import torch
from gymnasium import spaces
from safetensors import safe_open
from torch import nn

from .envs.utils.gym_spaces import json_to_space
from .nn_models import ActorArchiConfig, Block, ResidualActor
from .normalizers import ObsNormalizerConfig


class StudentActor(ResidualActor):
    """Use from_checkpoint() to inherit the Actor before adapting its input space."""

    def init_perception(self):
        self.init_depth_encoder()  # Official CNN: [B,1,36,64] -> [B,64,5,8]
        self.depth_proj = nn.Sequential(nn.Flatten(), nn.Linear(2560, 128))
        self.proprio_encoder = nn.Sequential(nn.Linear(93, 128), nn.ELU())
        self.gru = nn.GRU(input_size=256, hidden_size=256, num_layers=1, batch_first=True)
        self.fusion = nn.Linear(self.cfg.hidden_dim + self.gru.hidden_size, self.cfg.hidden_dim)

    @classmethod
    def from_checkpoint(cls, model_dir: str | Path) -> "StudentActor":
        """Read the official model/ directory on CPU; no Backward or LOGO is retained."""
        model_dir = Path(model_dir)
        with (model_dir / "config.json").open() as f:
            config = json.load(f)
        with (model_dir / "init_kwargs.json").open() as f:
            init_kwargs = json.load(f)

        obs_space = json_to_space(init_kwargs["obs_space"])
        actor_cfg = ActorArchiConfig(**config["archi"]["actor"])
        if actor_cfg.model != "residual":
            raise ValueError("StudentActor requires an I-BFM ResidualActor checkpoint.")
        student = cls(obs_space, config["archi"]["z_dim"], init_kwargs["action_dim"], actor_cfg)

        # Strictly load the original Actor BEFORE changing any input dimensions.
        # The official generic loader unconditionally uses strict=False.
        with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as checkpoint:
            actor_weights = {
                key.removeprefix("_actor."): checkpoint.get_tensor(key)
                for key in checkpoint.keys()
                if key.startswith("_actor.")
            }
            normalizer_weights = {
                key.removeprefix("_obs_normalizer."): checkpoint.get_tensor(key)
                for key in checkpoint.keys()
                if key.startswith("_obs_normalizer.")
                and not key.startswith("_obs_normalizer._normalizers.privileged_state.")
            }
        student.load_state_dict(actor_weights, strict=True)

        student.obs_space = spaces.Dict(
            {
                "state": spaces.Box(
                    low=obs_space["state"].low[:64],
                    high=obs_space["state"].high[:64],
                    dtype=obs_space["state"].dtype,
                ),
                "last_action": obs_space["last_action"],
                "history_actor": obs_space["history_actor"],
            }
        )
        student.input_filter = actor_cfg.input_filter.build(student.obs_space)
        obs_dim = student.input_filter.output_space.shape[0]  # 64 + 29 + 372 = 465
        # Reinitialize the changed input LayerNorm and Linear, including biases.
        # Every later embedding block and the entire policy retain loaded weights.
        student.embed_s[0] = Block(obs_dim, actor_cfg.hidden_dim, True)
        student.embed_z[0] = Block(obs_dim + config["archi"]["z_dim"], actor_cfg.hidden_dim, True)

        normalizer_cfg = ObsNormalizerConfig(**config["obs_normalizer"])
        normalizer_cfg = normalizer_cfg.model_copy(
            update={
                "normalizers": {key: normalizer_cfg.normalizers[key] for key in student.obs_space.spaces},
                "allow_mismatching_keys": False,
            }
        )
        student.obs_normalizer = normalizer_cfg.build(student.obs_space)
        for statistic in ("running_mean", "running_var"):
            key = f"_normalizers.state._normalizer.{statistic}"
            if normalizer_weights[key].shape != obs_space["state"].shape:
                raise ValueError(f"Checkpoint normalizer shape does not match state: {key}")
            normalizer_weights[key] = normalizer_weights[key][:64]
        student.obs_normalizer.load_state_dict(normalizer_weights, strict=True)
        student.obs_normalizer.requires_grad_(False)
        student.actor_std = config["actor_std"]
        student.init_perception()
        return student.train()

    def train(self, mode: bool = True) -> "StudentActor":
        super().train(mode)
        self.obs_normalizer.eval()  # Only observation statistics stay frozen.
        return self

    def forward(
        self,
        robot_state: torch.Tensor,  # [B,64]
        last_action: torch.Tensor,  # [B,29], previously executed action
        history_actor: torch.Tensor,  # [B,372], official layout
        depth: torch.Tensor,  # [B,1,36,64], already preprocessed
        z: torch.Tensor,  # [B,256], current canonical latent before Teacher LOGO
        hidden: torch.Tensor | None = None,  # [1,B,256], managed by the caller
    ) -> tuple[torch.Tensor, torch.Tensor]:
        observation = {"state": robot_state, "last_action": last_action, "history_actor": history_actor}
        with torch.no_grad():
            normalized_obs = self.obs_normalizer(observation)
        obs = self.input_filter(normalized_obs)  # [B,465], no Object Context or placeholder

        visual_feature = self.depth_proj(self.depth_encoder(depth))  # [B,128]
        proprio = torch.cat([robot_state, last_action], dim=-1)  # [B,93]
        proprio_feature = self.proprio_encoder(proprio)  # [B,128]
        feature = torch.cat([visual_feature, proprio_feature], dim=-1)  # [B,256]
        memory, next_hidden = self.gru(feature.unsqueeze(1), hidden)  # [B,1,256], [1,B,256]

        s_embedding = self.embed_s(obs)  # [B,cfg.hidden_dim//2]
        z_embedding = self.embed_z(torch.cat([obs, z], dim=-1))  # [B,cfg.hidden_dim//2]
        embedding = torch.cat([s_embedding, z_embedding, memory.squeeze(1)], dim=-1)  # [B,cfg.hidden_dim+256]
        embedding = self.fusion(embedding)  # [B,cfg.hidden_dim]
        dist = self._action_distribution(embedding, self.actor_std)  # Official policy, tanh and TruncatedNormal
        return dist.mean.float(), next_hidden
