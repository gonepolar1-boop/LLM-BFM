"""Depth-only camera geometry measurements in the robot pelvis frame."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf


class GeometryFeatures:
    """Build base-frame XYZ+valid maps from raw state64 and uint16 depth."""

    def __init__(self, robot_config: str | Path | None = None) -> None:
        import mujoco
        from humanoidverse.utils.helpers import D435I_CONFIG
        from humanoidverse.utils.robot_spec import load_robot_training_spec

        root = Path(__file__).resolve().parents[3]
        config_path = Path(robot_config or root / "configs/robots/g1_29dof.yaml")
        self.robot_config_path = config_path.expanduser().resolve()
        spec = load_robot_training_spec(self.robot_config_path)
        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(spec.robot.xml_path)
        self.data = mujoco.MjData(self.model)
        joints = list(spec.robot.control_joint_names)
        if len(joints) != 29:
            raise ValueError(f"Expected 29 control joints, got {len(joints)}")
        self.qpos_addresses = np.asarray(
            [int(self.model.joint(name).qposadr[0]) for name in joints], dtype=np.int32
        )
        self.default_angles = np.asarray(
            [float(spec.default_joint_angles[name]) for name in joints], dtype=np.float64
        )
        self.base_id = int(self.model.body(spec.robot.base_body).id)

        camera = OmegaConf.to_container(D435I_CONFIG, resolve=True)
        parent = str(camera["parent_body"]).rsplit("/", maxsplit=1)[-1]
        self.camera_parent_id = int(self.model.body(parent).id)
        self.camera_position = np.asarray(camera["pos"], dtype=np.float64)
        rotation = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rotation, np.asarray(camera["quat"], dtype=np.float64))
        self.camera_rotation = rotation.reshape(3, 3)
        self.height, self.width = int(camera["height"]), int(camera["width"])
        self.output_height, self.output_width = map(int, camera["depth_output_size"])
        self.depth_min = float(camera["depth_clip_min_m"])
        self.depth_max = float(camera["depth_clip_max_m"])

        self.source_y = np.minimum(
            np.floor((np.arange(self.output_height) + 0.5) * self.height
                     / self.output_height).astype(np.int32), self.height - 1
        )
        self.source_x = np.minimum(
            np.floor((np.arange(self.output_width) + 0.5) * self.width
                     / self.output_width).astype(np.int32), self.width - 1
        )
        pixel_x, pixel_y = np.meshgrid(self.source_x, self.source_y)
        focal = self.height / (2.0 * np.tan(np.deg2rad(float(camera["fovy"])) / 2.0))
        center_x, center_y = (self.width - 1) / 2, (self.height - 1) / 2
        ray_x = (pixel_x - center_x).astype(np.float32) / focal
        ray_y = (pixel_y - center_y).astype(np.float32) / focal
        # MuJoCo cameras look along -Z; image rows increase downward.
        self.camera_rays = np.stack((ray_x, -ray_y, -np.ones_like(ray_x)), axis=-1)

    def from_state_depth(
        self,
        state64: np.ndarray | torch.Tensor,
        depth_mm: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Return float32 [N,4,36,64]: pelvis XYZ meters and valid mask."""
        device = state64.device if isinstance(state64, torch.Tensor) else None
        states = state64.detach().float().cpu().numpy() if isinstance(state64, torch.Tensor) else np.asarray(state64)
        depths = depth_mm.detach().cpu().numpy() if isinstance(depth_mm, torch.Tensor) else np.asarray(depth_mm)
        single = states.ndim == 1 and depths.ndim == 2
        if states.ndim == 1:
            states = states[None]
        if depths.ndim == 2:
            depths = depths[None]
        if states.ndim != 2 or states.shape[1] != 64:
            raise ValueError(f"state64 must be [N,64], got {states.shape}")
        if depths.shape != (len(states), self.height, self.width):
            raise ValueError(f"depth_mm must be [N,{self.height},{self.width}], got {depths.shape}")
        if not np.isfinite(states[:, :29]).all():
            raise ValueError("state64 joint positions must be finite")

        sampled = depths[:, self.source_y[:, None], self.source_x[None, :]]
        depth_m = sampled.astype(np.float32) * 0.001
        valid = (
            np.isfinite(depth_m) & (depth_m > self.depth_min)
            & (depth_m <= self.depth_max) & (sampled < np.iinfo(np.uint16).max)
        )
        points_camera = self.camera_rays[None] * depth_m[..., None]
        points = np.zeros(
            (len(states), 4, self.output_height, self.output_width), dtype=np.float32
        )
        for i, state in enumerate(states):
            self.data.qpos[:] = self.model.qpos0
            self.data.qpos[self.qpos_addresses] = state[:29] + self.default_angles
            self.mujoco.mj_kinematics(self.model, self.data)
            base_r = self.data.xmat[self.base_id].reshape(3, 3)
            parent_r = self.data.xmat[self.camera_parent_id].reshape(3, 3)
            base_p, parent_p = self.data.xpos[self.base_id], self.data.xpos[self.camera_parent_id]
            r_bp = base_r.T @ parent_r
            t_bp = base_r.T @ (parent_p - base_p)
            r_bc = r_bp @ self.camera_rotation
            t_bc = t_bp + r_bp @ self.camera_position
            points_base = points_camera[i] @ r_bc.T + t_bc
            points_base[~valid[i]] = 0.0
            points[i, :3] = np.moveaxis(points_base.astype(np.float32), -1, 0)
            points[i, 3] = valid[i].astype(np.float32)

        result = torch.from_numpy(points)
        if device is not None:
            result = result.to(device=device, dtype=torch.float32)
        return result[0] if single else result
