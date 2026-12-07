#!/usr/bin/env python3
"""Sequential estimator ablations followed by paired original-task rollouts."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "baseline_gru128": [],
    "wide_gru256": ["--hidden-dim", "256"],
    "gated_gru128": ["--fusion-type", "gated"],
    "residual_gru128": ["--depth-encoder-type", "residual"],
    "fk_gru128": ["--fk-features"],
    "combined_ema": ["--hidden-dim", "256", "--depth-encoder-type", "residual",
                     "--fusion-type", "gated", "--fk-features", "--depth-validity", "--ema-decay", "0.995"],
}


def plot_training(output, state, methods=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = ("loss/total", "overall/all/position_rmse_m", "overall/all/rotation_geodesic_deg")
    titles = ("Validation loss", "Position coordinate RMSE [m]", "Rotation geodesic [deg]")
    for method in (methods or VARIANTS):
        validation = output / method / "validation.csv"
        training = output / method / "train.csv"
        if not validation.exists():
            continue
        with validation.open() as stream:
            rows = list(csv.DictReader(stream))
        epochs = [int(row["epoch"]) for row in rows]
        for ax, metric, title in zip(axes.flat, metrics, titles):
            ax.plot(epochs, [float(row[metric]) for row in rows], label=method, linewidth=1)
            ax.set_title(title)
        with training.open() as stream:
            epoch_rows = {int(row["epoch"]): row for row in csv.DictReader(stream)}
        axes[1, 1].plot(list(epoch_rows), [float(row.get("loss/optimization_total", row["loss/total"])) for row in epoch_rows.values()], label=method, linewidth=1)
    axes[1, 1].set_title("Training optimization loss")
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output / "learning_curves.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-pid", type=int)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/object_state_experiments")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.wait_for_pid:
        print(f"[experiments] waiting for original baseline PID {args.wait_for_pid}", flush=True)
        while Path(f"/proc/{args.wait_for_pid}").exists():
            time.sleep(30)
    state = {}
    for method, options in VARIANTS.items():
        work = output / method
        for limit in (400, 800):
            summary_path = work / "training_summary.json"
            summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
            if summary.get("converged"):
                break
            if summary.get("last_epoch", 0) >= limit:
                continue
            command = [
                str(ROOT / ".venv/bin/python"), "-m", "humanoidverse.train_state_estimator",
                "--work-dir", str(work), "--epochs", str(limit), "--patience", "30",
                "--min-epochs", "80", "--scheduler", "plateau", "--scheduler-patience", "8",
                "--min-lr", "3e-6", "--convergence-window", "15", "--convergence-tolerance", "0.02",
                *options,
            ]
            if (work / "checkpoint/latest.pt").exists():
                command.append("--resume")
            print(f"[experiments] training {method} to convergence; cap={limit}", flush=True)
            with (output / f"{method}.log").open("a") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
            if result.returncode:
                state[method] = {"status": "training_error", "returncode": result.returncode}
                break
        summary_path = work / "training_summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        if summary.get("converged"):
            state[method] = {"status": "converged", **summary}
        elif method not in state:
            state[method] = {"status": "not_converged", **summary}
        (output / "experiments.json").write_text(json.dumps(state, indent=2) + "\n")
    plot_training(output, state)
    # The physical oracle baseline may already have been run while training.
    checkpoints = ["oracle"] + [
        str(output / name / "checkpoint/best.pt")
        for name in VARIANTS if state.get(name, {}).get("status") == "converged"
    ]
    for scope in ("full", "policy"):
        command = [
            str(ROOT / ".venv/bin/python"), "scripts/evaluate_object_state.py",
            "--checkpoint", *checkpoints, "--scope", scope,
            "--episodes", str(args.episodes), "--max-steps", "3000",
            "--output-dir", str(output / "closed_loop"),
        ]
        print(f"[experiments] paired closed-loop scope={scope}", flush=True)
        with (output / f"evaluation_{scope}.log").open("a") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        state[f"evaluation_{scope}"] = {"status": "finished" if result.returncode == 0 else "error",
                                       "returncode": result.returncode}
        (output / "experiments.json").write_text(json.dumps(state, indent=2) + "\n")
    print("[experiments] completed; inspect experiments.json for convergence and evaluation status.", flush=True)


if __name__ == "__main__":
    main()
