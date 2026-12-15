"""Batched BFM-Zero latent fitting for recorded physical joint targets."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from .model import ActionMapping, FrozenBFM0


def fit_latents(
    bfm: FrozenBFM0,
    observation: Mapping[str, Any],
    target_q: torch.Tensor,
    mapping: ActionMapping,
    initial_z: torch.Tensor | None,
    max_steps: int = 96,
    dls_steps: int = 6,
    tolerance: float = 1e-5,
    lr: float = 0.05,
) -> dict[str, Any]:
    """Fit one projected latent per observation row to its physical ``target_q``.

    The Adam phase is vectorized across rows, while each row has independent best-state,
    convergence, and early-stop tracking. Hard rows receive a per-row damped least-squares
    refinement, one extra random initialization, and a final refinement. DLS Jacobians are
    always formed from a single row so gradients cannot cross samples.

    Returns torch tensors ``z`` [B,256], ``q_target`` [B,29], ``error`` [B] (physical
    joint-target MSE in radians squared), ``valid`` [B], and a list of row-wise stop reasons.
    A latent is valid only when its finite best physical action fit reaches ``tolerance``.
    """
    if max_steps < 0 or dls_steps < 0:
        raise ValueError("max_steps and dls_steps must be non-negative")
    if tolerance < 0 or lr <= 0:
        raise ValueError("tolerance must be non-negative and lr must be positive")
    device = bfm.device

    # This core can be called by a data pipeline wrapped in inference_mode. Turn it off so
    # z remains differentiable while the Actor and normalizer parameters stay frozen.
    with torch.inference_mode(False), torch.enable_grad():
        obs = {
            key: torch.as_tensor(value, device=device, dtype=torch.float32).clone()
            for key, value in observation.items()
        }
        batch_size = obs["state"].shape[0]
        target = torch.as_tensor(target_q, device=device, dtype=torch.float32).clone()
        if target.shape != (batch_size, 29):
            raise ValueError(f"target_q must have shape [{batch_size},29], got {tuple(target.shape)}")
        if initial_z is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(1729)
            initial = bfm.project_z(torch.randn((batch_size, 256), generator=generator, device=device))
        else:
            initial = torch.as_tensor(initial_z, device=device, dtype=torch.float32).clone()
            if initial.shape != (batch_size, 256):
                raise ValueError(f"initial_z must have shape [{batch_size},256], got {tuple(initial.shape)}")

        generator = torch.Generator(device=device)
        generator.manual_seed(271828)

        def physical_error(z: torch.Tensor, obs_batch: Mapping[str, torch.Tensor], target_batch: torch.Tensor):
            raw = bfm.raw_action(obs_batch, bfm.project_z(z))
            # The straight-through mapping has the exact clipped physical forward value.
            predicted = mapping(raw, straight_through=True)
            return (predicted - target_batch).square().mean(-1), predicted

        def optimize_group(
            obs_batch: Mapping[str, torch.Tensor],
            target_batch: torch.Tensor,
            starts: torch.Tensor,
            steps: int,
        ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
            count = starts.shape[0]
            z = torch.nn.Parameter(bfm.project_z(starts.detach().clone()))
            optimizer = torch.optim.Adam([z], lr=lr)
            best_z = z.detach().clone()
            best_error = torch.full((count,), float("inf"), device=device)
            reasons = ["adam_max_steps"] * count
            active = torch.ones((count,), device=device, dtype=torch.bool)
            stagnant = torch.zeros((count,), device=device, dtype=torch.long)

            for step in range(steps + 1):
                errors, _ = physical_error(z, obs_batch, target_batch)
                finite = torch.isfinite(errors)
                with torch.no_grad():
                    improved = finite & (errors < best_error)
                    best_error[improved] = errors.detach()[improved]
                    best_z[improved] = bfm.project_z(z.detach())[improved]
                    newly_invalid = active & ~finite
                    for index in torch.nonzero(newly_invalid, as_tuple=False).flatten().tolist():
                        reasons[index] = "nonfinite"
                    active &= finite

                    reached = active & (best_error <= tolerance)
                    for index in torch.nonzero(reached, as_tuple=False).flatten().tolist():
                        reasons[index] = "adam_tolerance" if step else "initial_tolerance"
                    active &= ~reached

                    stagnant = torch.where(active & improved, torch.zeros_like(stagnant), stagnant)
                    stagnant = torch.where(active & ~improved, stagnant + 1, stagnant)
                    plateau = active & (step >= 8) & (stagnant >= 12)
                    for index in torch.nonzero(plateau, as_tuple=False).flatten().tolist():
                        reasons[index] = "adam_plateau"
                    active &= ~plateau

                if not bool(active.any()) or step >= steps:
                    break

                optimizer.zero_grad(set_to_none=True)
                loss = errors[active].mean()
                if not torch.isfinite(loss):
                    with torch.no_grad():
                        for index in torch.nonzero(active, as_tuple=False).flatten().tolist():
                            reasons[index] = "nonfinite"
                    break
                loss.backward()
                with torch.no_grad():
                    previous_z = z.detach().clone()
                optimizer.step()
                with torch.no_grad():
                    projected = bfm.project_z(z)
                    z.copy_(torch.where(active[:, None], projected, previous_z))
                    for state_value in optimizer.state[z].values():
                        if isinstance(state_value, torch.Tensor) and state_value.shape == z.shape:
                            state_value[~active] = 0

            # The best evaluated point, not the last Adam iterate, is always retained.
            return best_z.detach(), best_error.detach(), reasons

        def refine_rows(
            row_indices: torch.Tensor,
            best_z: torch.Tensor,
            best_error: torch.Tensor,
            reasons: list[str],
        ) -> None:
            for row in row_indices.tolist():
                current = best_z[row].detach().clone()
                current_error = float(best_error[row])
                if not torch.isfinite(best_error[row]):
                    reasons[row] = "nonfinite"
                    continue
                if current_error <= tolerance or dls_steps == 0:
                    continue

                single_obs = {key: value[row:row + 1] for key, value in obs.items()}

                def output(candidate: torch.Tensor) -> torch.Tensor:
                    projected = bfm.project_z(candidate.unsqueeze(0))
                    raw = bfm.raw_action(single_obs, projected)
                    return mapping(raw, straight_through=False)[0]

                reason = "dls_max_steps"
                for _ in range(dls_steps):
                    jacobian = torch.autograd.functional.jacobian(output, current, vectorize=True)
                    with torch.no_grad():
                        current_q = output(current)
                        residual = target[row] - current_q
                        if not torch.isfinite(jacobian).all() or not torch.isfinite(residual).all():
                            reason = "nonfinite"
                            break
                        gram = jacobian @ jacobian.T
                        damping = 1e-4 * gram.diagonal().mean().clamp_min(0.0) + 1e-8
                        identity = torch.eye(gram.shape[0], device=device, dtype=gram.dtype)
                        try:
                            solved = torch.linalg.solve(gram + damping * identity, residual)
                        except torch.cuda.OutOfMemoryError:
                            raise
                        except RuntimeError:
                            reason = "dls_singular"
                            break
                        delta = jacobian.T @ solved
                        delta_norm = float(delta.norm())
                        delta = delta * min(1.0, 3.0 / max(delta_norm, 1e-12))
                        factors = torch.tensor(
                            [0.0, 0.0625, 0.125, 0.25, 0.5, 1.0], device=device, dtype=current.dtype
                        )
                        candidates = bfm.project_z(current.unsqueeze(0) + factors[:, None] * delta.unsqueeze(0))
                        expanded_obs = {
                            key: value.expand(factors.numel(), -1)
                            for key, value in single_obs.items()
                        }
                        candidate_raw = bfm.raw_action(expanded_obs, candidates)
                        candidate_q = mapping(candidate_raw, straight_through=False)
                        candidate_errors = (candidate_q - target[row]).square().mean(-1)
                        choice = int(candidate_errors.argmin())
                        chosen_error = float(candidate_errors[choice])
                        if not torch.isfinite(candidate_errors[choice]):
                            reason = "nonfinite"
                            break
                        if choice == 0 or chosen_error >= current_error - 1e-12:
                            reason = "dls_stationary"
                            break
                        current = candidates[choice].detach()
                        current_error = chosen_error
                        best_z[row] = current
                        best_error[row] = current_error
                        if current_error <= tolerance:
                            reason = "dls_tolerance"
                            break
                reasons[row] = reason

        if batch_size == 0:
            return {
                "z": initial.detach(),
                "q_target": target.detach(),
                "error": torch.empty((0,), device=device),
                "valid": torch.empty((0,), device=device, dtype=torch.bool),
                "stop_reason": [],
            }

        best_z, best_error, stop_reason = optimize_group(obs, target, initial, max_steps)
        hard = torch.nonzero(torch.isfinite(best_error) & (best_error > tolerance), as_tuple=False).flatten()
        refine_rows(hard, best_z, best_error, stop_reason)

        hard = torch.nonzero(torch.isfinite(best_error) & (best_error > tolerance), as_tuple=False).flatten()
        if hard.numel():
            hard_obs = {key: value.index_select(0, hard) for key, value in obs.items()}
            hard_target = target.index_select(0, hard)
            extra_starts = bfm.project_z(
                torch.randn((hard.numel(), 256), generator=generator, device=device, dtype=torch.float32)
            )
            extra_steps = 0 if max_steps == 0 else max(1, min(max_steps, max(16, max_steps // 3)))
            extra_z, extra_error, extra_reason = optimize_group(hard_obs, hard_target, extra_starts, extra_steps)
            with torch.no_grad():
                improved = torch.isfinite(extra_error) & (extra_error < best_error.index_select(0, hard))
                selected = hard[improved]
                best_z[selected] = extra_z[improved]
                best_error[selected] = extra_error[improved]
                for local_index, row in enumerate(hard.tolist()):
                    if bool(improved[local_index]):
                        stop_reason[row] = f"extra_init_{extra_reason[local_index]}"
            hard = torch.nonzero(torch.isfinite(best_error) & (best_error > tolerance), as_tuple=False).flatten()
            refine_rows(hard, best_z, best_error, stop_reason)

        with torch.no_grad():
            best_z = bfm.project_z(best_z.detach())
            raw = bfm.raw_action(obs, best_z)
            q_target = mapping(raw, straight_through=False)
            error = (q_target - target).square().mean(-1)
            finite = torch.isfinite(error) & torch.isfinite(best_z).all(dim=-1)
            valid = finite & (error <= tolerance)
            for row in range(batch_size):
                if not bool(finite[row]):
                    stop_reason[row] = "nonfinite"
                elif bool(valid[row]) and error[row] <= tolerance and stop_reason[row] in (
                    "adam_max_steps", "adam_plateau", "dls_stationary", "dls_max_steps"
                ):
                    stop_reason[row] = "tolerance"

        return {
            "z": best_z.detach(),
            "q_target": q_target.detach(),
            "error": error.detach(),
            "valid": valid.detach(),
            "stop_reason": stop_reason,
        }
