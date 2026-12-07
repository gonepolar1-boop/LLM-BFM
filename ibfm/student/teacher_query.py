"""Checkpoint-compatible Teacher loading, reward inference, and action replay."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn


@dataclass
class _LoadedModule:
    tensors: int = 0
    parameter_numel: int = 0


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_paths(checkpoint: str | Path) -> tuple[Path, Path]:
    path = Path(checkpoint).expanduser().resolve()
    model_dir = path / "model" if (path / "model" / "config.json").is_file() else path
    if not (model_dir / "config.json").is_file() or not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"No model/config.json and model.safetensors under {path}.")
    return path if model_dir != path else path.parent, model_dir


def _canonical_task(task: str) -> str:
    return {"push": "push_box", "carry": "carry_box", "kick": "kick_box"}.get(task, task)


def _task_overlays(task: str, ibfm_root: Path) -> list[Path]:
    task = task.lower().replace("-", "_")
    if task in {"push", "push_box"}:
        names = ["tasks/push_box/runtime_dependencies/code_overlay", "tasks/common/code_overlay"]
    elif task in {"carry", "carry_box"}:
        names = ["tasks/common/code_overlay"]
    elif task in {"kick", "kick_box"}:
        names = ["tasks/kick_box/runtime_dependencies/code_overlay", "tasks/common/code_overlay"]
    else:
        raise ValueError("task must be one of push_box, carry_box, or kick_box.")
    overlays = [ibfm_root / name for name in names]
    for overlay in overlays:
        if not (overlay / "humanoidverse/agents/fb/model.py").is_file():
            raise FileNotFoundError(f"Expected the task FB overlay at {overlay}.")
    return overlays


def _activate_overlay(task: str) -> Path:
    ibfm_root = Path(__file__).resolve().parents[1]
    overlays = _task_overlays(task, ibfm_root)
    import_paths = [*overlays, ibfm_root]
    for path in reversed(import_paths):
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)

    package_paths = {
        "humanoidverse": "humanoidverse",
        "humanoidverse.agents": "humanoidverse/agents",
        "humanoidverse.agents.fb": "humanoidverse/agents/fb",
    }
    for package_name, relative in package_paths.items():
        package = sys.modules.get(package_name)
        if package is not None and hasattr(package, "__path__"):
            desired = [str(path / relative) for path in overlays]
            package.__path__ = desired + [value for value in package.__path__ if value not in desired]

    target = overlays[0] / "humanoidverse/agents/fb/model.py"
    loaded = sys.modules.get("humanoidverse.agents.fb.model")
    if loaded is not None:
        loaded_path = Path(loaded.__file__).resolve()
        if _file_sha256(loaded_path) != _file_sha256(target):
            raise RuntimeError(
                "A non-matching humanoidverse.agents.fb.model is already imported. "
                "Start a fresh Python process with the task overlay active before loading TeacherQuery."
            )
    return target


def _require_overlay(target: Path) -> tuple[Any, Any]:
    import importlib

    importlib.invalidate_caches()
    from humanoidverse.agents import fb as fb_package
    from humanoidverse.agents.fb.model import FBModel
    from humanoidverse.agents.load_utils import MODEL_NAME_TO_CLASS, load_model_from_checkpoint_dir

    loaded_path = Path(sys.modules["humanoidverse.agents.fb.model"].__file__).resolve()
    if _file_sha256(loaded_path) != _file_sha256(target):
        raise RuntimeError(f"Loaded FB model does not match selected task overlay: {loaded_path}.")
    if not hasattr(fb_package, "__path__"):
        raise RuntimeError("The selected FB overlay is not an extendable package.")
    return FBModel, (MODEL_NAME_TO_CLASS, load_model_from_checkpoint_dir)


def _read_build_kwargs(model_dir: Path) -> dict[str, Any]:
    from humanoidverse.agents.envs.utils.gym_spaces import json_to_space

    json_path = model_dir / "init_kwargs.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"Expected official init_kwargs.json in {model_dir}.")
    value = json.loads(json_path.read_text())
    if "obs_space" in value:
        value["obs_space"] = json_to_space(value["obs_space"])
    if "obs_space" not in value or "action_dim" not in value:
        raise ValueError("Teacher init kwargs must include obs_space and action_dim.")
    return value


def _state_numel(shape: tuple[int, ...]) -> int:
    return math.prod(shape)


def _load_module(module: nn.Module, prefix: str, reader: Any, keys: set[str]) -> _LoadedModule:
    expected = module.state_dict()
    loaded: dict[str, torch.Tensor] = {}
    report = _LoadedModule()
    named_parameters = dict(module.named_parameters())
    missing: list[str] = []
    mismatched: list[str] = []
    for name, target in expected.items():
        source_name = f"{prefix}.{name}"
        if source_name not in keys:
            missing.append(source_name)
            continue
        source = reader.get_tensor(source_name)
        if tuple(source.shape) != tuple(target.shape):
            mismatched.append(f"{source_name}: checkpoint{tuple(source.shape)} != model{tuple(target.shape)}")
            continue
        loaded[name] = source
        report.tensors += 1
        if name in named_parameters:
            report.parameter_numel += named_parameters[name].numel()
    if missing or mismatched:
        details = "; ".join((missing[:4] + mismatched[:4]))
        raise RuntimeError(f"Incomplete {prefix} checkpoint coverage: {details}.")
    module.load_state_dict(loaded, strict=True)
    return report


def _checkpoint_parameter_numel(reader: Any, keys: set[str]) -> int:
    ignored = ("running_mean", "running_var", "num_batches_tracked")
    return sum(
        _state_numel(tuple(reader.get_slice(name).get_shape()))
        for name in keys
        if not name.endswith(ignored)
    )


def _model_load_report(model: nn.Module, actor: nn.Module, backward: nn.Module, normalizer: nn.Module, mode: str, *, loaded_tensors: int, loaded_parameters: int, checkpoint_parameters: int) -> dict[str, Any]:
    actor_params = sum(parameter.numel() for parameter in actor.parameters())
    backward_params = sum(parameter.numel() for parameter in backward.parameters())
    normalizer_params = sum(parameter.numel() for parameter in normalizer.parameters())
    total_params = sum(parameter.numel() for parameter in model.parameters())
    return {
        "mode": mode,
        "actor_parameter_numel": actor_params,
        "backward_parameter_numel": backward_params,
        "normalizer_parameter_numel": normalizer_params,
        "loaded_parameter_numel": loaded_parameters,
        "checkpoint_parameter_numel": checkpoint_parameters,
        "parameter_coverage": (loaded_parameters / checkpoint_parameters) if checkpoint_parameters else 1.0,
        "loaded_tensor_count": loaded_tensors,
        "resident_model_parameter_numel": total_params,
    }


class TeacherQuery:
    """Frozen official Teacher with exact overlay, observation, and z semantics."""

    def __init__(self, model: nn.Module, *, task: str, checkpoint_dir: Path, load_report: dict[str, Any]):
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.task = _canonical_task(task)
        self.checkpoint_dir = checkpoint_dir
        self.load_report = load_report
        self.device = next(model.parameters()).device

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        *,
        task: str = "carry",
        device: torch.device | str = "cpu",
        load_mode: str = "actor_only",
    ) -> "TeacherQuery":
        if load_mode not in {"actor_only", "official"}:
            raise ValueError("load_mode must be 'actor_only' or 'official'.")
        overlay = _activate_overlay(task)
        FBModel, loader_api = _require_overlay(overlay)
        model_name_to_class, official_loader = loader_api
        root, model_dir = _checkpoint_paths(checkpoint_dir)
        device = torch.device(device)
        config_json = json.loads((model_dir / "config.json").read_text())
        model_name = config_json.get("name")
        if model_name not in model_name_to_class:
            raise ValueError(f"Unsupported Teacher model name {model_name!r}.")
        model_class = model_name_to_class[model_name]
        config_json["device"] = device.type
        model_config = model_class.config_class(**config_json)
        if int(model_config.archi.z_dim) != 256:
            raise ValueError(f"Teacher checkpoint z_dim must be 256, got {model_config.archi.z_dim}.")
        if model_config.sphere_log_mode not in {"actor", "all"}:
            raise ValueError(
                "Teacher checkpoint must use sphere_log_mode='actor' or 'all' to reproduce the saved policy interface."
            )

        if load_mode == "official":
            model = official_loader(root, device=device.type, strict=False)
            model.to(device)
            if not isinstance(model._actor, nn.Module) or not isinstance(model._backward_map, nn.Module):
                raise TypeError("Official model loader did not provide actor and backward map.")
            report = _validate_loaded_model(model, model_dir, load_mode)
        else:
            model = _load_actor_only(model_config, _read_build_kwargs(model_dir), model_dir, FBModel, device)
            report = model._teacher_load_report
        return cls(model, task=task, checkpoint_dir=model_dir, load_report=report)

    def query(self, observation: Mapping[str, torch.Tensor], z: torch.Tensor) -> torch.Tensor:
        """Run the official frozen policy.act path and return its raw-action mean."""

        observation = self._to_device(observation)
        z = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            return self.model.act(observation, z, mean=True).float()

    def query_with_prompt(self, observation: Mapping[str, torch.Tensor], z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return canonical-z Teacher prompt and action from official policy.act."""

        observation = self._to_device(observation)
        z = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            normalized = self.model._normalize(observation)
            prompt = self.model.actor_prompt(normalized, z)
            with torch.autocast(
                device_type=self.model.device,
                dtype=self.model.amp_dtype,
                enabled=self.model.cfg.amp,
            ):
                distribution = self.model._actor(normalized, prompt, self.model.cfg.actor_std)
                action = distribution.mean.float()
        return {"prompt": prompt.float(), "action": action}

    def query_actor_prompt(self, observation: Mapping[str, torch.Tensor], prompt: torch.Tensor) -> torch.Tensor:
        """Call the official actor directly with a saved LOGO prompt."""

        observation = self._to_device(observation)
        prompt = torch.as_tensor(prompt, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            normalized = self.model._normalize(observation)
            with torch.autocast(
                device_type=self.model.device,
                dtype=self.model.amp_dtype,
                enabled=self.model.cfg.amp,
            ):
                distribution = self.model._actor(normalized, prompt, self.model.cfg.actor_std)
                return distribution.mean.float()

    def query_hdf5_episode(
        self,
        path: str | Path,
        indices: slice | list[int] | None = None,
    ) -> dict[str, Any]:
        """Replay saved p and z against the exact HDF5 Teacher observations."""

        import h5py
        import numpy as np

        with h5py.File(path, "r") as source:
            stored_task = source.attrs.get("task", "")
            if isinstance(stored_task, bytes):
                stored_task = stored_task.decode("utf-8")
            if stored_task and _canonical_task(stored_task) != self.task:
                raise ValueError(f"Episode task {stored_task!r} does not match loaded overlay task {self.task!r}.")

            def read(name: str) -> np.ndarray:
                value = np.asarray(source[name][...])
                return value if indices is None else value[indices]

            observation = {
                "state": torch.from_numpy(np.concatenate((read("state"), read("policy_state_context")), axis=-1)),
                "privileged_state": torch.from_numpy(
                    np.concatenate((read("privileged_self"), read("policy_privileged_context")), axis=-1)
                ),
                "last_action": torch.from_numpy(read("last_action")),
                "history_actor": torch.from_numpy(read("history_actor")),
            }
            z = torch.from_numpy(read("actions/z"))
            saved_prompt = torch.from_numpy(read("actions/actor_prompt"))
            saved_action = torch.from_numpy(read("actions/raw_action"))

        observation = self._to_device(observation)
        z = z.to(self.device)
        saved_prompt = saved_prompt.to(self.device)
        saved_action = saved_action.to(self.device)
        prompt_action = self.query_actor_prompt(observation, saved_prompt)
        policy_action = self.query(observation, z)
        return {
            "observation": observation,
            "z": z,
            "saved_prompt": saved_prompt,
            "saved_raw_action": saved_action,
            "actor_action_from_saved_prompt": prompt_action,
            "policy_action_from_saved_z": policy_action,
            "saved_prompt_error": _action_error(prompt_action, saved_action),
            "saved_z_policy_error": _action_error(policy_action, saved_action),
        }

    def _to_device(self, observation: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        for key, value in observation.items():
            result[key] = torch.as_tensor(value, dtype=torch.float32, device=self.device)
        return result


def _load_actor_only(
    model_config: Any,
    build_kwargs: dict[str, Any],
    model_dir: Path,
    FBModel: Any,
    device: torch.device,
) -> nn.Module:
    from safetensors import safe_open

    obs_space, action_dim = build_kwargs["obs_space"], int(build_kwargs["action_dim"])
    arch = model_config.archi
    if getattr(arch.actor, "model", None) != "residual":
        raise ValueError("Actor-only loading is restricted to the official ResidualActor architecture.")
    actor = arch.actor.build(obs_space, arch.z_dim, action_dim)
    backward = arch.b.build(obs_space, arch.z_dim)
    normalizer = model_config.obs_normalizer.build(obs_space)
    path = model_dir / "model.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        actor_report = _load_module(actor, "_actor", reader, keys)
        backward_report = _load_module(backward, "_backward_map", reader, keys)
        normalizer_report = _load_module(normalizer, "_obs_normalizer", reader, keys)
        checkpoint_parameters = _checkpoint_parameter_numel(reader, keys)
        loaded_tensors = actor_report.tensors + backward_report.tensors + normalizer_report.tensors
        loaded_parameters = actor_report.parameter_numel + backward_report.parameter_numel + normalizer_report.parameter_numel

    model = FBModel.__new__(FBModel)
    nn.Module.__init__(model)
    model.obs_space = obs_space
    model.action_dim = action_dim
    model.cfg = model_config
    model.device = device.type
    model.amp_dtype = torch.bfloat16
    model._actor = actor
    model._backward_map = backward
    model._obs_normalizer = normalizer
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    report = _model_load_report(
        model,
        actor,
        backward,
        normalizer,
        "actor_only",
        loaded_tensors=loaded_tensors,
        loaded_parameters=loaded_parameters,
        checkpoint_parameters=checkpoint_parameters,
    )
    model._teacher_load_report = report
    return model


def _validate_loaded_model(model: nn.Module, model_dir: Path, mode: str) -> dict[str, Any]:
    from safetensors import safe_open

    actor, backward, normalizer = model._actor, model._backward_map, model._obs_normalizer
    path = model_dir / "model.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        reports = [
            _load_module_coverage(actor, "_actor", reader, keys),
            _load_module_coverage(backward, "_backward_map", reader, keys),
            _load_module_coverage(normalizer, "_obs_normalizer", reader, keys),
        ]
        checkpoint_parameters = _checkpoint_parameter_numel(reader, keys)
    return _model_load_report(
        model,
        actor,
        backward,
        normalizer,
        mode,
        loaded_tensors=sum(item.tensors for item in reports),
        loaded_parameters=sum(item.parameter_numel for item in reports),
        checkpoint_parameters=checkpoint_parameters,
    )


def _load_module_coverage(module: nn.Module, prefix: str, reader: Any, keys: set[str]) -> _LoadedModule:
    expected = module.state_dict()
    parameters = dict(module.named_parameters())
    report = _LoadedModule()
    errors: list[str] = []
    for name, target in expected.items():
        source_name = f"{prefix}.{name}"
        if source_name not in keys:
            errors.append(f"missing {source_name}")
            continue
        source = reader.get_tensor(source_name)
        if tuple(source.shape) != tuple(target.shape):
            errors.append(f"shape mismatch {source_name}")
            continue
        loaded = target.detach().to(device="cpu")
        if not torch.equal(loaded, source):
            errors.append(f"weights differ for {source_name}")
        report.tensors += 1
        if name in parameters:
            report.parameter_numel += parameters[name].numel()
    if errors:
        raise RuntimeError("Official loader did not restore query weights exactly: " + ", ".join(errors[:6]))
    return report


def _action_error(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    if prediction.shape != target.shape:
        raise ValueError(f"Action shape mismatch: predicted {tuple(prediction.shape)}, target {tuple(target.shape)}.")
    difference = (prediction.float() - target.float()).abs()
    return {
        "max_abs": float(difference.max().item()) if difference.numel() else 0.0,
        "mean_abs": float(difference.mean().item()) if difference.numel() else 0.0,
        "rmse": float(difference.square().mean().sqrt().item()) if difference.numel() else 0.0,
    }
