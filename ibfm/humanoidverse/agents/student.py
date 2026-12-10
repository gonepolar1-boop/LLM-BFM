import json
from pathlib import Path

import torch
from gymnasium import spaces
from safetensors import safe_open
from torch import nn

from .envs.utils.gym_spaces import json_to_space, space_to_json
from .nn_models import ActorArchiConfig, Block, ResidualActor
from .normalizers import ObsNormalizerConfig


class StudentActor(ResidualActor):
    """Use from_checkpoint() to inherit the Actor before adapting its input space."""

    def __init__(self, obs_space, z_dim, action_dim, cfg):
        super().__init__(obs_space, z_dim, action_dim, cfg)
        self.obs_space = obs_space
        self.z_dim = z_dim
        self.action_dim = action_dim

    def init_perception(self):
        self.init_depth_encoder()  # Official CNN: [B,1,36,64] -> [B,64,5,8]
        self.depth_proj = nn.Sequential(nn.Flatten(), nn.Linear(2560, 128))
        self.proprio_encoder = nn.Sequential(nn.Linear(93, 128), nn.ELU())
        self.gru = nn.GRU(input_size=256, hidden_size=256, num_layers=1, batch_first=True)
        self.fusion = nn.Linear(self.cfg.hidden_dim + self.gru.hidden_size, self.cfg.hidden_dim)

    def get_config(self) -> dict:
        return {
            "actor": self.cfg.model_dump(),
            "obs_space": space_to_json(self.obs_space),
            "obs_normalizer": self.obs_normalizer.cfg.model_dump(),
            "z_dim": self.z_dim,
            "action_dim": self.action_dim,
            "actor_std": self.actor_std,
        }

    @classmethod
    def from_config(cls, config: dict) -> "StudentActor":
        """Rebuild a saved Student without reading the original Teacher checkpoint."""
        obs_space = json_to_space(config["obs_space"])
        student = cls(obs_space, config["z_dim"], config["action_dim"], ActorArchiConfig(**config["actor"]))
        student.obs_normalizer = ObsNormalizerConfig(**config["obs_normalizer"]).build(obs_space)
        student.obs_normalizer.requires_grad_(False)
        student.actor_std = config["actor_std"]
        student.init_perception()
        return student.train()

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

    def encode(
        self,
        robot_state: torch.Tensor,
        last_action: torch.Tensor,
        history_actor: torch.Tensor,
        depth: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode real history once; changing z never advances this GRU."""
        single_step = robot_state.ndim == 2
        batch_size = robot_state.shape[0]
        sequence_length = 1 if single_step else robot_state.shape[1]
        robot_state = robot_state.reshape(-1, robot_state.shape[-1])
        last_action = last_action.reshape(-1, last_action.shape[-1])
        observation = {
            "state": robot_state,
            "last_action": last_action,
            "history_actor": history_actor.reshape(-1, history_actor.shape[-1]),
        }
        with torch.no_grad():
            normalized_obs = self.obs_normalizer(observation)
        obs = self.input_filter(normalized_obs)  # [B*T,465]
        visual = self.depth_proj(self.depth_encoder(depth.reshape(-1, *depth.shape[-3:])))
        proprio = self.proprio_encoder(torch.cat([robot_state, last_action], dim=-1))
        feature = torch.cat([visual, proprio], dim=-1).reshape(batch_size, sequence_length, -1)
        memory, next_hidden = self.gru(feature, hidden)  # [B,T,256], [1,B,256]
        obs = obs.reshape(batch_size, sequence_length, -1)
        if single_step:
            return obs[:, 0], memory[:, 0], next_hidden
        return obs, memory, next_hidden

    def action_from_encoding(
        self,
        obs: torch.Tensor,
        memory: torch.Tensor,
        z: torch.Tensor,
        *,
        return_features: bool = False,
    ):
        """Apply the original policy to z, or K counterfactual z values per frame."""
        if z.ndim == obs.ndim + 1:  # [B,T,K,Z], with the same real memory for all K
            obs = obs.unsqueeze(-2).expand(*z.shape[:-1], obs.shape[-1])
            memory = memory.unsqueeze(-2).expand(*z.shape[:-1], memory.shape[-1])
        shape = z.shape[:-1]
        obs = obs.reshape(-1, obs.shape[-1])
        memory = memory.reshape(-1, self.gru.hidden_size)
        z = z.reshape(-1, self.z_dim)
        s_embedding = self.embed_s(obs)
        z_embedding = self.embed_z(torch.cat([obs, z], dim=-1))
        embedding = self.fusion(torch.cat([s_embedding, z_embedding, memory], dim=-1))
        raw_action = self._action_distribution(embedding, self.actor_std).mean.float()
        raw_action = raw_action.reshape(*shape, self.action_dim)
        if return_features:
            return raw_action, embedding.reshape(*shape, self.cfg.hidden_dim)
        return raw_action

    def forward(
        self,
        robot_state: torch.Tensor,  # [B,64] or [B,T,64]
        last_action: torch.Tensor,  # [B,29] or [B,T,29]
        history_actor: torch.Tensor,  # [B,372] or [B,T,372]
        depth: torch.Tensor,  # [B,1,36,64] or [B,T,1,36,64]
        z: torch.Tensor,  # [B,256] or [B,T,256], canonical latent before LOGO
        hidden: torch.Tensor | None = None,  # [1,B,256], owned by the caller
        *,
        return_features: bool = False,
    ):
        obs, memory, next_hidden = self.encode(robot_state, last_action, history_actor, depth, hidden)
        action = self.action_from_encoding(obs, memory, z, return_features=return_features)
        if return_features:
            raw_action, feature = action
            return raw_action, next_hidden, feature
        return action, next_hidden
