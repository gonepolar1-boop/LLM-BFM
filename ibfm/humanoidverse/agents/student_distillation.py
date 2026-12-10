"""Frozen inference access to an official I-BFM teacher checkpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .fb.agent import FBAgent
from .load_utils import load_model_from_checkpoint_dir


def checkpoint_sha256(checkpoint_dir: str | Path) -> str:
    root = Path(checkpoint_dir).resolve(strict=True)
    digest = hashlib.sha256()
    for path in (
        root / "config.json",
        root / "model" / "config.json",
        root / "model" / "init_kwargs.json",
        root / "model" / "model.safetensors",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


class FrozenTeacher:
    """Frozen official FB teacher with action, policy feature, and differentiable value access."""

    _OBS_KEYS = ("state", "privileged_state", "last_action", "history_actor")

    def __init__(self, model: torch.nn.Module, device: str | torch.device, pessimism_penalty: float):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.model.requires_grad_(False)
        self.pessimism_penalty = float(pessimism_penalty)

    @classmethod
    def from_checkpoint(
        cls, checkpoint_dir: str | Path, device: str | torch.device = "cpu"
    ) -> "FrozenTeacher":
        checkpoint_dir = Path(checkpoint_dir)
        with (checkpoint_dir / "config.json").open("r", encoding="utf-8") as stream:
            config = json.load(stream)
        try:
            penalty = float(config["agent"]["train"]["actor_pessimism_penalty"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Checkpoint config is missing agent.train.actor_pessimism_penalty") from exc
        device = torch.device(device)
        model = load_model_from_checkpoint_dir(
            str(checkpoint_dir), device="cpu", strict=False
        )
        return cls(model, device, penalty)

    def _prepare(self, obs: dict[str, torch.Tensor], z: torch.Tensor):
        obs = {key: obs[key].to(self.device, dtype=torch.float32) for key in self._OBS_KEYS}
        return obs, z.to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def action(self, obs: dict[str, torch.Tensor], z: torch.Tensor) -> torch.Tensor:
        obs, z = self._prepare(obs, z)
        return self.model.act(obs, z, mean=True).float()

    @torch.no_grad()
    def features(self, obs: dict[str, torch.Tensor], z: torch.Tensor) -> torch.Tensor:
        """Capture the official actor embedding immediately before its policy MLP."""
        obs, z = self._prepare(obs, z)
        captured = []
        handle = self.model._actor.policy.register_forward_pre_hook(
            lambda _module, args: captured.append(args[0])
        )
        try:
            self.model.act(obs, z, mean=True)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError(f"Expected one actor policy call, captured {len(captured)}.")
        return captured[0].detach()

    def value(
        self,
        obs: dict[str, torch.Tensor],
        z: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Return pessimism-adjusted Q while preserving gradients to action."""
        obs, z = self._prepare(obs, z)
        action = action.to(self.device, dtype=torch.float32)
        normalized_obs = self.model._normalize(obs)
        prompt = self.model.value_prompt(normalized_obs, z)
        forward = self.model._forward_map(normalized_obs, prompt, action)
        q_ensemble = (forward * prompt).sum(dim=-1)
        return FBAgent.get_targets_uncertainty(None, q_ensemble, self.pessimism_penalty)[2]
