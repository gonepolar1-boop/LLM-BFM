"""Kick-specific post-Actor quiet-action mixes and low-height guard.

``quiet_action_callable`` must return the already normalized and clipped
``get_up_stand`` action for the current observation. In recurrent Student use,
the caller must evaluate it without advancing or replacing the live hidden state.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence

import numpy as np


_CONTROL_DT = 0.02


class KickActionGuard:
    """Apply the archived Kick controller's post-policy action adjustments."""

    def __init__(self, names: Sequence[str], environment: Mapping[str, str] = os.environ):
        self.names = tuple(str(name) for name in names)
        if not self.names:
            raise ValueError("KickActionGuard requires the controlled joint names")

        self.arm_joint_indices = np.asarray([
            index for index, name in enumerate(self.names)
            if any(part in name for part in ("shoulder", "elbow", "wrist"))
        ], dtype=np.int64)
        self.waist_joint_indices = np.asarray([
            index for index, name in enumerate(self.names) if name.startswith("waist_")
        ], dtype=np.int64)
        self.leg_joint_indices = np.asarray([
            index for index, name in enumerate(self.names)
            if any(part in name for part in ("hip", "knee", "ankle"))
        ], dtype=np.int64)

        def number(name: str, default: str) -> float:
            try:
                value = float(environment.get(name, default))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be numeric") from exc
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            return value

        def integer(name: str, default: str) -> int:
            try:
                return int(environment.get(name, default))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be an integer") from exc

        self.height_guard_arm_weight = number("UFO_KICK_HEIGHT_GUARD_ARM_WEIGHT", "0")
        self.height_guard_waist_weight = number("UFO_KICK_HEIGHT_GUARD_WAIST_WEIGHT", "0")
        self.height_guard_leg_weight = number("UFO_KICK_HEIGHT_GUARD_LEG_WEIGHT", "0")
        self.height_guard_enter_m = number("UFO_KICK_HEIGHT_GUARD_ENTER_M", "0.72")
        self.height_guard_exit_m = number("UFO_KICK_HEIGHT_GUARD_EXIT_M", "0.78")
        self.height_guard_dwell_steps = integer("UFO_KICK_HEIGHT_GUARD_DWELL_STEPS", "2")
        self.height_guard_ramp_s = number("UFO_KICK_HEIGHT_GUARD_RAMP_S", "0.2")
        self.height_guard_max_active_s = number("UFO_KICK_HEIGHT_GUARD_MAX_ACTIVE_S", "0")
        self.height_guard_cooldown_s = number("UFO_KICK_HEIGHT_GUARD_COOLDOWN_S", "0")
        self.height_guard_enabled = any(weight > 0.0 for weight in (
            self.height_guard_arm_weight, self.height_guard_waist_weight,
            self.height_guard_leg_weight,
        ))
        if any(not 0.0 <= weight <= 1.0 for weight in (
            self.height_guard_arm_weight, self.height_guard_waist_weight,
            self.height_guard_leg_weight,
        )):
            raise ValueError("Kick height guard joint weights must be in [0, 1]")
        if (not 0.0 < self.height_guard_enter_m < self.height_guard_exit_m
                or self.height_guard_dwell_steps < 1 or self.height_guard_ramp_s <= 0.0
                or self.height_guard_max_active_s < 0.0 or self.height_guard_cooldown_s < 0.0):
            raise ValueError("Invalid Kick height guard thresholds, dwell, or ramp")
        if self.height_guard_enabled and (
            self.arm_joint_indices.size != 14 or self.waist_joint_indices.size != 3
            or self.leg_joint_indices.size != 12
        ):
            raise ValueError("Kick height guard requires the 29-DoF G1 joint layout")

        self.arm_stand_weight = number("UFO_KICK_ARM_STAND_WEIGHT", "0")
        self.waist_stand_weight = number("UFO_KICK_WAIST_STAND_WEIGHT", "0")
        if not 0.0 <= self.arm_stand_weight <= 1.0:
            raise ValueError("UFO_KICK_ARM_STAND_WEIGHT must be in [0, 1]")
        if not 0.0 <= self.waist_stand_weight <= 1.0:
            raise ValueError("UFO_KICK_WAIST_STAND_WEIGHT must be in [0, 1]")
        if self.waist_stand_weight > 0.0 and self.waist_joint_indices.size != 3:
            raise ValueError(f"Expected 3 G1 waist joints, found {self.waist_joint_indices.size}")
        self.arm_stand_near_weight = number(
            "UFO_KICK_ARM_STAND_NEAR_WEIGHT", str(self.arm_stand_weight)
        )
        self.arm_stand_near_gap = number("UFO_KICK_ARM_STAND_NEAR_GAP_M", "0.08")
        self.arm_stand_far_gap = number("UFO_KICK_ARM_STAND_FAR_GAP_M", "0.18")
        self.stop_stand_weight = number("UFO_KICK_STOP_STAND_WEIGHT", "0")
        self.release_arm_stand_weight = number("UFO_KICK_RELEASE_ARM_STAND_WEIGHT", "0")
        if not self.arm_stand_weight <= self.arm_stand_near_weight <= 1.0:
            raise ValueError("UFO_KICK_ARM_STAND_NEAR_WEIGHT must be in [base, 1]")
        if not 0.0 <= self.arm_stand_near_gap < self.arm_stand_far_gap:
            raise ValueError("arm-stand near/far gaps must be nonnegative and increasing")
        if not 0.0 <= self.stop_stand_weight <= 1.0:
            raise ValueError("UFO_KICK_STOP_STAND_WEIGHT must be in [0, 1]")
        if not 0.0 <= self.release_arm_stand_weight <= 1.0:
            raise ValueError("UFO_KICK_RELEASE_ARM_STAND_WEIGHT must be in [0, 1]")
        if self.arm_stand_weight > 0.0 and self.arm_joint_indices.size != 14:
            raise ValueError(f"Expected 14 G1 arm joints, found {self.arm_joint_indices.size}")

        self.height_guard_active = False
        self.height_guard_low_steps = 0
        self.height_guard_weight = 0.0
        self.height_guard_active_steps = 0
        self.height_guard_cooldown_steps = 0

    def apply(
        self,
        current_action: np.ndarray,
        *,
        mode: str,
        metrics: Mapping[str, object],
        surface_distance: float | Sequence[float] | np.ndarray | None,
        quiet_action_callable: Callable[[], np.ndarray] | None,
    ) -> tuple[np.ndarray, dict[str, float | int]]:
        """Return the adjusted normalized action and matching guard diagnostics."""
        action = np.asarray(current_action, dtype=np.float32).copy()
        if action.shape != (len(self.names),) or not np.isfinite(action).all():
            raise ValueError(f"current_action must be finite [{len(self.names)}]")
        if not isinstance(mode, str):
            raise ValueError("mode must be a string")

        drive_mode = mode.startswith("push_direct_drive")
        release_mode = mode.startswith("push_direct_release")
        stop_mode = mode.startswith("push_direct_stop")
        applied_arm_stand_weight = 0.0
        quiet_action: np.ndarray | None = None

        def get_quiet_action() -> np.ndarray | None:
            nonlocal quiet_action
            if quiet_action_callable is None:
                return None
            if quiet_action is None:
                value = quiet_action_callable()
                if hasattr(value, "detach"):
                    value = value.detach().cpu().numpy()
                quiet_action = np.asarray(value, dtype=np.float32)
                if quiet_action.shape != action.shape or not np.isfinite(quiet_action).all():
                    raise ValueError(f"quiet action must be finite [{len(self.names)}]")
            return quiet_action

        if (
            ((self.arm_stand_weight > 0.0 or self.arm_stand_near_weight > 0.0) and drive_mode)
            or (self.release_arm_stand_weight > 0.0 and release_mode)
        ) and self.arm_joint_indices.size:
            if surface_distance is None:
                raise ValueError("surface_distance is required for Kick arm-stand mixing")
            distances = np.asarray(surface_distance, dtype=np.float64)
            if distances.size == 0 or not np.isfinite(distances).all():
                raise ValueError("surface_distance must contain finite values")
            hand_gap = float(np.min(distances))
            near_fraction = float(np.clip(
                (self.arm_stand_far_gap - hand_gap)
                / (self.arm_stand_far_gap - self.arm_stand_near_gap),
                0.0, 1.0,
            ))
            effective_arm_weight = (
                self.arm_stand_weight
                + (self.arm_stand_near_weight - self.arm_stand_weight) * near_fraction
            )
            if release_mode:
                effective_arm_weight = self.release_arm_stand_weight
            quiet = get_quiet_action()
            if quiet is not None:
                applied_arm_stand_weight = effective_arm_weight
                indices = self.arm_joint_indices
                action[indices] = (
                    (1.0 - effective_arm_weight) * action[indices]
                    + effective_arm_weight * quiet[indices]
                )
                if self.waist_stand_weight > 0.0 and drive_mode:
                    indices = self.waist_joint_indices
                    action[indices] = (
                        (1.0 - self.waist_stand_weight) * action[indices]
                        + self.waist_stand_weight * quiet[indices]
                    )

        if self.stop_stand_weight > 0.0 and stop_mode:
            quiet = get_quiet_action()
            if quiet is not None:
                action = (1.0 - self.stop_stand_weight) * action + self.stop_stand_weight * quiet

        if self.height_guard_enabled and drive_mode:
            try:
                root_height = float(metrics["root_height"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("metrics['root_height'] is required for Kick height guard") from exc
            if not np.isfinite(root_height):
                raise ValueError("metrics['root_height'] must be finite")

            if self.height_guard_active:
                self.height_guard_active_steps += 1
                timed_out = (
                    self.height_guard_max_active_s > 0.0
                    and self.height_guard_active_steps
                    >= max(1, round(self.height_guard_max_active_s / _CONTROL_DT))
                )
                if root_height >= self.height_guard_exit_m or timed_out:
                    self.height_guard_active = False
                    self.height_guard_active_steps = 0
                    self.height_guard_cooldown_steps = round(
                        self.height_guard_cooldown_s / _CONTROL_DT
                    )
            elif self.height_guard_cooldown_steps > 0:
                self.height_guard_cooldown_steps -= 1
                self.height_guard_low_steps = 0
            else:
                self.height_guard_low_steps = (
                    self.height_guard_low_steps + 1
                    if root_height < self.height_guard_enter_m else 0
                )
                if self.height_guard_low_steps >= self.height_guard_dwell_steps:
                    self.height_guard_active = True
                    self.height_guard_active_steps = 0

            target_weight = 1.0 if self.height_guard_active else 0.0
            ramp_step = min(1.0, _CONTROL_DT / self.height_guard_ramp_s)
            self.height_guard_weight += float(np.clip(
                target_weight - self.height_guard_weight, -ramp_step, ramp_step
            ))
            if self.height_guard_weight > 0.0:
                quiet = get_quiet_action()
                if quiet is not None:
                    for indices, max_weight in (
                        (self.arm_joint_indices, self.height_guard_arm_weight),
                        (self.waist_joint_indices, self.height_guard_waist_weight),
                        (self.leg_joint_indices, self.height_guard_leg_weight),
                    ):
                        weight = max_weight * self.height_guard_weight
                        if weight > 0.0:
                            action[indices] = (
                                (1.0 - weight) * action[indices] + weight * quiet[indices]
                            )
        else:
            self.height_guard_active = False
            self.height_guard_low_steps = 0
            self.height_guard_weight = 0.0
            self.height_guard_active_steps = 0
            self.height_guard_cooldown_steps = 0

        diagnostics: dict[str, float | int] = {
            "kick_arm_stand_weight": float(applied_arm_stand_weight),
            "kick_height_guard_active": int(self.height_guard_active),
            "kick_height_guard_weight": float(self.height_guard_weight),
            "kick_height_guard_cooldown_steps": int(self.height_guard_cooldown_steps),
        }
        return action, diagnostics
