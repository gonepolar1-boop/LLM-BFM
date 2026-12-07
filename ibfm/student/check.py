"""Check actual Teacher replay, Student causality, masks, gradients and restore."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from student.dataset import StudentSequenceDataset
from student.model import StudentActor, StudentConfig
from student.teacher_query import TeacherQuery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(4728)
    report = {"teacher_replay": []}
    for task in ("push_box", "carry_box", "kick_box"):
        teacher = TeacherQuery.from_checkpoint(args.teacher_checkpoint, task=task, device=args.device)
        for path in sorted((Path(args.dataset_root) / task).glob("*.h5")):
            import h5py
            with h5py.File(path) as file:
                indices = np.unique(np.linspace(0, len(file["state"]) - 1, 16).astype(int)).tolist()
            replay = teacher.query_hdf5_episode(path, indices)
            item = {"task": task, "episode": path.name,
                    "saved_z": replay["saved_z_policy_error"], "saved_p": replay["saved_prompt_error"]}
            assert max(item["saved_z"]["max_abs"], item["saved_p"]["max_abs"]) < 1e-4, item
            report["teacher_replay"].append(item)
    dataset = StudentSequenceDataset(args.dataset_root, args.split_dir, "train")
    batch = next(dataset.iter_tbptt_batches(2, 4, shuffle_episodes=True, seed=4728))
    assert set(batch["observation"]) == {"depth", "state", "last_action", "history_actor"}
    model = StudentActor.from_teacher(teacher.model, StudentConfig(use_command=False)).to(args.device).eval()
    observation = {key: value.to(args.device) for key, value in batch["observation"].items()}
    z, command = batch["z"].to(args.device), batch["command"].to(args.device)

    def forbidden_backward(*args, **kwargs):
        raise AssertionError("Student called the privileged Teacher Backward")

    teacher.model._backward_map.forward = forbidden_backward
    with torch.no_grad():
        sequence, final_hidden = model(observation, z, command, return_hidden=True)
        hidden, actions = None, []
        for step in range(4):
            action, hidden = model({key: value[:, step] for key, value in observation.items()},
                                   z[:, step], command[:, step], hidden=hidden, return_hidden=True)
            actions.append(action)
        causal_error = float((sequence - torch.stack(actions, 1)).abs().max())
        assert causal_error < 2e-5
        mask = torch.zeros((2, 4), dtype=torch.bool, device=args.device)
        _, padded_hidden = model(observation, z, command, hidden=final_hidden, valid_mask=mask, return_hidden=True)
        assert torch.equal(final_hidden, padded_hidden)
        reset = torch.tensor([[True], [False]], device=args.device)
        step_obs = {key: value[:, 0] for key, value in observation.items()}
        reset_action, _ = model(step_obs, z[:, 0], command[:, 0], hidden=final_hidden,
                                reset_mask=reset, return_hidden=True)
        fresh_action = model({key: value[:1] for key, value in step_obs.items()}, z[:1, 0], command[:1, 0])
        assert torch.allclose(reset_action[:1], fresh_action, atol=2e-5, rtol=0)
    model.train()
    action = model(observation, z, command)
    loss = (action - batch["raw_action"].to(args.device)).square().mean()
    loss.backward()
    assert model.condition_adapter[-1].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.actor.parameters())
    model.eval()
    # Include the trainer's NumPy RNG field to exercise its real checkpoint format.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "student.pt"
        torch.save({**model.checkpoint_state(), "numpy_state": np.random.get_state()}, path)
        restored = StudentActor.from_checkpoint(path, device=args.device)
        with torch.no_grad():
            restore_error = float((model(observation, z, command) - restored(observation, z, command)).abs().max())
        assert restore_error < 1e-6
    report.update({"inheritance": model.inheritance_report, "causal_max_abs": causal_error,
                   "restore_max_abs": restore_error, "backprop_loss": float(loss.detach()),
                   "padding_preserves_hidden": True, "slot_reset": True, "student_no_backward": True})
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "teacher_replay"}), flush=True)


if __name__ == "__main__":
    main()
