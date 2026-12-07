"""Sequence model for depth-based object state estimation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..base import BaseConfig


def orthonormalize_rotation(rotation_6d: Tensor, eps: float = 1e-6) -> Tensor:
    """Orthonormalize concatenated rotated +X tangent and +Z normal axes.

    The input/output convention matches humanoidverse.utils.torch_utils.quat_to_tan_norm:
    the first three values are the rotated +X axis and the last three are
    the rotated +Z axis. Degenerate vectors use deterministic perpendicular
    fallbacks so the result remains a valid rotation without dividing by zero.
    """
    tangent = rotation_6d[..., :3]
    normal = rotation_6d[..., 3:]

    tangent_norm = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
    tangent_unit = tangent / tangent_norm.clamp_min(eps)
    tangent_fallback = torch.zeros_like(tangent)
    tangent_fallback[..., 0] = 1.0
    tangent_unit = torch.where(
        tangent_norm > eps, tangent_unit, tangent_fallback
    )

    normal_orthogonal = normal - (
        (normal * tangent_unit).sum(dim=-1, keepdim=True) * tangent_unit
    )
    normal_orthogonal = normal_orthogonal - (
        (normal_orthogonal * tangent_unit).sum(dim=-1, keepdim=True)
        * tangent_unit
    )
    normal_norm = torch.linalg.vector_norm(
        normal_orthogonal, dim=-1, keepdim=True
    )
    normal_unit = normal_orthogonal / normal_norm.clamp_min(eps)

    # Pick the coordinate axis least aligned with the tangent, then project it
    # into the tangent's perpendicular plane for a stable degenerate fallback.
    least_aligned = tangent_unit.abs().argmin(dim=-1)
    basis = F.one_hot(least_aligned, num_classes=3).to(dtype=tangent_unit.dtype)
    normal_fallback = basis - (
        (basis * tangent_unit).sum(dim=-1, keepdim=True) * tangent_unit
    )
    normal_fallback = normal_fallback / torch.linalg.vector_norm(
        normal_fallback, dim=-1, keepdim=True
    ).clamp_min(eps)
    normal_unit = torch.where(
        normal_norm > eps, normal_unit, normal_fallback
    )

    # Re-close the frame to remove residual float error in the X/Z dot product.
    bitangent = F.normalize(
        torch.cross(normal_unit, tangent_unit, dim=-1), dim=-1, eps=eps
    )
    normal_unit = F.normalize(
        torch.cross(tangent_unit, bitangent, dim=-1), dim=-1, eps=eps
    )
    return torch.cat((tangent_unit, normal_unit), dim=-1)


def rotation_6d_to_matrix(rotation_6d: Tensor, eps: float = 1e-6) -> Tensor:
    """Convert tangent/+Z-normal 6D rotations to matrices with axes as columns."""
    axes = orthonormalize_rotation(rotation_6d, eps=eps)
    tangent = axes[..., :3]
    normal = axes[..., 3:]
    bitangent = torch.cross(normal, tangent, dim=-1)
    return torch.stack((tangent, bitangent, normal), dim=-1)


class ResidualDepthEncoder(nn.Module):
    """Small residual CNN with the same output shape as the baseline encoder."""

    def __init__(self, input_channels: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
        )
        self.blocks = nn.Sequential(
            ResidualConvBlock(16, 32, stride=2),
            ResidualConvBlock(32, 64, stride=2),
        )

    def forward(self, depth: Tensor) -> Tensor:
        return self.blocks(self.stem(depth))


class ResidualConvBlock(nn.Module):
    """Two-layer residual convolution block with a strided projection skip."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        )
        self.activation = nn.ELU()

    def forward(self, value: Tensor) -> Tensor:
        residual = self.skip(value)
        value = self.activation(self.conv1(value))
        return self.activation(self.conv2(value) + residual)


class PointCloudMeasurementHead(nn.Module):
    """Pointwise encoding and confidence-weighted pooling of a base-frame cloud."""

    def __init__(self, feature_dim: int = 64) -> None:
        super().__init__()
        self.point_encoder = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=1),
            nn.ELU(),
            nn.Conv2d(32, feature_dim, kernel_size=1),
            nn.ELU(),
        )
        self.attention = nn.Conv2d(feature_dim, 1, kernel_size=1)
        self.summary = nn.Sequential(
            nn.Linear(feature_dim * 2 + 4, 128),
            nn.ELU(),
            nn.Linear(128, feature_dim),
            nn.ELU(),
        )
        self.position_head = nn.Linear(feature_dim, 3)
        self.rotation_head = nn.Linear(feature_dim, 6)
        self.visibility_head = nn.Linear(feature_dim, 1)

    def forward(
        self, geometry: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        xyz = geometry[:, :3].float()
        finite = torch.isfinite(geometry).all(dim=1, keepdim=True)
        valid = (geometry[:, 3:4].float() > 0.5) & finite
        xyz = torch.where(valid, xyz, torch.zeros_like(xyz))
        point_input = torch.cat((xyz, valid.float()), dim=1)
        point_features = self.point_encoder(point_input)

        mask = valid.flatten(start_dim=1)
        logits = self.attention(point_features).flatten(start_dim=1).float()
        logits = logits.masked_fill(~mask, -1.0e4)
        weights = torch.softmax(logits, dim=-1) * mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)

        flattened = point_features.flatten(start_dim=2).float()
        weighted_feature = (flattened * weights.unsqueeze(1)).sum(dim=-1)
        has_points = mask.any(dim=-1, keepdim=True)
        maximum_feature = flattened.masked_fill(
            ~mask.unsqueeze(1), -1.0e4
        ).amax(dim=-1)
        maximum_feature = torch.where(
            has_points, maximum_feature, torch.zeros_like(maximum_feature)
        )
        weighted_xyz = (
            xyz.flatten(start_dim=2).float() * weights.unsqueeze(1)
        ).sum(dim=-1)
        valid_fraction = valid.float().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1)

        latent = self.summary(
            torch.cat(
                (weighted_feature, maximum_feature, weighted_xyz, valid_fraction),
                dim=-1,
            )
        )
        position = self.position_head(latent).float()
        rotation = orthonormalize_rotation(self.rotation_head(latent).float())
        visibility = self.visibility_head(latent).float()
        confidence = torch.sigmoid(visibility)
        return latent, position, rotation, visibility, confidence, valid_fraction


class ObjectStateEstimatorConfig(BaseConfig):
    hidden_dim: Literal[128, 256] = 128
    depth_embedding_dim: Literal[128] = 128
    proprio_embedding_dim: Literal[64] = 64
    proprio_dim: int = 93
    depth_channels: Literal[1, 2] = 1
    depth_encoder_type: Literal["baseline", "residual"] = "baseline"
    fusion_type: Literal["concat", "gated"] = "concat"
    geometry_measurement: bool = False
    rotation_representation: Literal["rotated_x_tangent_then_z_normal"] = (
        "rotated_x_tangent_then_z_normal"
    )

    def build(
        self,
        normalization: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> ObjectStateEstimator:
        return ObjectStateEstimator(normalization=normalization, cfg=self)


class ObjectStateEstimator(nn.Module):
    """Depth + proprioception recurrent estimator with sequence-aware padding."""

    input_depth_shape = (1, 36, 64)
    proprio_dim = 93
    output_dims = {
        "position": 3,
        "rotation": 6,
        "linear_vel": 3,
        "angular_vel": 3,
        "contact": 2,
        "visibility": 1,
    }
    _normalized_targets = ("position", "linear_vel", "angular_vel")

    def __init__(
        self,
        normalization: Mapping[str, Mapping[str, Any]] | None = None,
        cfg: ObjectStateEstimatorConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or ObjectStateEstimatorConfig()
        self.hidden_size = self.cfg.hidden_dim
        self.proprio_dim = self.cfg.proprio_dim
        self.depth_channels = self.cfg.depth_channels
        if self.proprio_dim < 1:
            raise ValueError("proprio_dim must be a positive integer")
        self.input_depth_shape = (self.depth_channels, 36, 64)
        fusion_dim = (
            self.cfg.depth_embedding_dim + self.cfg.proprio_embedding_dim
        )

        if self.cfg.depth_encoder_type == "baseline":
            self.depth_encoder = nn.Sequential(
                nn.Conv2d(self.depth_channels, 16, kernel_size=3, stride=2, padding=1),
                nn.ELU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.ELU(),
            )
        else:
            self.depth_encoder = ResidualDepthEncoder(self.depth_channels)
        self.depth_projection = nn.Sequential(
            nn.Linear(64 * 5 * 8, self.cfg.depth_embedding_dim),
            nn.LayerNorm(self.cfg.depth_embedding_dim),
        )
        self.proprio_encoder = nn.Sequential(
            nn.Linear(self.proprio_dim, 128),
            nn.ELU(),
            nn.Linear(128, self.cfg.proprio_embedding_dim),
        )
        if self.cfg.fusion_type == "gated":
            self.depth_gate_projection = nn.Linear(
                self.cfg.depth_embedding_dim, fusion_dim
            )
            self.proprio_gate_projection = nn.Linear(
                self.cfg.proprio_embedding_dim, fusion_dim
            )
            self.fusion_gate = nn.Linear(fusion_dim, fusion_dim)
        self.gru = nn.GRU(
            input_size=fusion_dim,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        if self.cfg.geometry_measurement:
            self.geometry_frontend = PointCloudMeasurementHead()
            self.geometry_projection = nn.Sequential(
                nn.Linear(64 + 3 + 6 + 1 + 1, fusion_dim),
                nn.LayerNorm(fusion_dim),
            )
            # Exact no-op at initialization lets a baseline checkpoint warm-start
            # without changing its first geometry-enabled predictions.
            self.geometry_gate = nn.Parameter(torch.zeros(fusion_dim))

        self.position_head = nn.Linear(self.hidden_size, 3)
        self.rotation_head = nn.Linear(self.hidden_size, 6)
        self.linear_vel_head = nn.Linear(self.hidden_size, 3)
        self.angular_vel_head = nn.Linear(self.hidden_size, 3)
        self.contact_head = nn.Linear(self.hidden_size, 2)
        self.visibility_head = nn.Linear(self.hidden_size, 1)

        for name in self._normalized_targets:
            if normalization is None:
                mean = torch.zeros(3, dtype=torch.float32)
                std = torch.ones(3, dtype=torch.float32)
            else:
                mean = torch.as_tensor(
                    normalization[name]["mean"], dtype=torch.float32
                )
                std = torch.as_tensor(
                    normalization[name]["std"], dtype=torch.float32
                )
            self.register_buffer(f"{name}_mean", mean)
            self.register_buffer(f"{name}_std", std)

    def _run_gru(
        self,
        features: Tensor,
        initial_hidden: Tensor,
        lengths: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        batch_size, time_steps, _ = features.shape
        with torch.autocast(device_type=features.device.type, enabled=False):
            features = features.float()
            initial_hidden = initial_hidden.float()
            if lengths is None:
                return self.gru(features, initial_hidden)

            lengths = torch.as_tensor(
                lengths, device="cpu", dtype=torch.long
            )
            active_cpu = torch.nonzero(lengths != 0, as_tuple=False).flatten()
            active = active_cpu.to(features.device)
            outputs = features.new_zeros((batch_size, time_steps, self.hidden_size))
            final_hidden = initial_hidden
            if active.numel() == 0:
                return outputs, final_hidden

            active_features = features.index_select(0, active)
            active_hidden = initial_hidden.index_select(1, active)
            active_lengths = lengths.index_select(0, active_cpu)
            packed = pack_padded_sequence(
                active_features,
                active_lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_output, active_final_hidden = self.gru(packed, active_hidden)
            active_output, _ = pad_packed_sequence(
                packed_output, batch_first=True, total_length=time_steps
            )
            outputs = outputs.index_copy(0, active, active_output)
            final_hidden = initial_hidden.index_copy(
                1, active, active_final_hidden
            )
            return outputs, final_hidden

    def _denormalize(self, name: str, value: Tensor) -> Tensor:
        mean = getattr(self, f"{name}_mean")
        std = getattr(self, f"{name}_std")
        return value * std + mean

    def forward(
        self,
        depth: Tensor,
        proprio: Tensor,
        hidden: Tensor | None = None,
        *,
        lengths: Tensor | None = None,
        reset: Tensor | None = None,
        geometry: Tensor | None = None,
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Estimate object state from one frame or a padded sequence.

        Sequence inputs are depth [B,T,C,36,64] and proprio [B,T,D], where C
        and D are configured by depth_channels and proprio_dim.
        Single-step inputs may omit T: depth [B,C,36,64] and proprio [B,D].
        lengths gives each sequence's valid prefix length; zero-length lanes
        preserve their incoming hidden state. reset zeros selected lanes'
        incoming hidden state before processing the sequence.
        """
        single_step = depth.ndim == 4
        if single_step:
            depth = depth.unsqueeze(1)
            proprio = proprio.unsqueeze(1)

        batch_size, time_steps = depth.shape[:2]
        depth_features = self.depth_encoder(
            depth.reshape(batch_size * time_steps, *self.input_depth_shape)
        )
        depth_features = self.depth_projection(depth_features.flatten(start_dim=1))
        proprio_features = self.proprio_encoder(
            proprio.reshape(batch_size * time_steps, self.proprio_dim)
        )
        if self.cfg.fusion_type == "gated":
            fusion_inputs = torch.cat((depth_features, proprio_features), dim=-1)
            gate = torch.sigmoid(self.fusion_gate(fusion_inputs))
            fused = (
                gate * self.depth_gate_projection(depth_features)
                + (1.0 - gate) * self.proprio_gate_projection(proprio_features)
            )
        else:
            fused = torch.cat((depth_features, proprio_features), dim=-1)
        measurement_outputs: dict[str, Tensor] | None = None
        if self.cfg.geometry_measurement:
            if geometry is None:
                raise ValueError(
                    "geometry_measurement is enabled but geometry was not provided"
                )
            geometry = torch.as_tensor(
                geometry, device=depth.device, dtype=torch.float32
            )
            if geometry.ndim == 4:
                geometry = geometry.unsqueeze(1)
            if tuple(geometry.shape[:2]) != (batch_size, time_steps):
                raise ValueError(
                    "geometry batch/time dimensions must match depth: "
                    f"got {tuple(geometry.shape[:2])}, expected {(batch_size, time_steps)}"
                )
            if tuple(geometry.shape[2:]) != (4, 36, 64):
                raise ValueError(
                    "geometry must have shape [B,T,4,36,64] with XYZ+valid channels, "
                    f"got {tuple(geometry.shape)}"
                )
            point_latent, measurement_position, measurement_rotation, measurement_visibility, measurement_confidence, valid_fraction = (
                self.geometry_frontend(
                    geometry.reshape(batch_size * time_steps, 4, 36, 64)
                )
            )
            geometry_input = torch.cat(
                (
                    point_latent.float(),
                    measurement_position,
                    measurement_rotation,
                    measurement_confidence,
                    valid_fraction,
                ),
                dim=-1,
            )
            geometry_delta = self.geometry_projection(geometry_input)
            fused = fused + self.geometry_gate.unsqueeze(0) * geometry_delta
            measurement_outputs = {
                "measurement_position": measurement_position.reshape(
                    batch_size, time_steps, 3
                ),
                "measurement_rotation": measurement_rotation.reshape(
                    batch_size, time_steps, 6
                ),
                "measurement_visibility": measurement_visibility.reshape(
                    batch_size, time_steps, 1
                ),
                "measurement_confidence": measurement_confidence.reshape(
                    batch_size, time_steps, 1
                ),
            }
        elif geometry is not None:
            raise ValueError(
                "geometry was provided but geometry_measurement is disabled"
            )

        fused = fused.reshape(
            batch_size,
            time_steps,
            self.cfg.depth_embedding_dim + self.cfg.proprio_embedding_dim,
        )

        if hidden is None:
            initial_hidden = torch.zeros(
                1,
                batch_size,
                self.hidden_size,
                dtype=torch.float32,
                device=fused.device,
            )
        else:
            initial_hidden = hidden.to(device=fused.device, dtype=torch.float32)

        if reset is not None:
            reset_mask = torch.as_tensor(
                reset, device=fused.device, dtype=torch.bool
            )
            initial_hidden = initial_hidden.masked_fill(
                reset_mask.view(1, batch_size, 1), 0.0
            )

        recurrent, new_hidden = self._run_gru(fused, initial_hidden, lengths)

        # Keep rotation normalization outside reduced precision for stability.
        raw_rotation = self.rotation_head(recurrent).float()
        predictions = {
            "position": self._denormalize(
                "position", self.position_head(recurrent)
            ),
            "rotation": orthonormalize_rotation(raw_rotation),
            "linear_vel": self._denormalize(
                "linear_vel", self.linear_vel_head(recurrent)
            ),
            "angular_vel": self._denormalize(
                "angular_vel", self.angular_vel_head(recurrent)
            ),
            "contact": self.contact_head(recurrent),
            "visibility": self.visibility_head(recurrent),
        }

        if measurement_outputs is not None:
            predictions.update(measurement_outputs)

        if single_step:
            predictions = {name: value[:, 0] for name, value in predictions.items()}
        return predictions, new_hidden

