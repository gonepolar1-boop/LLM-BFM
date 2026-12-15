"""Replay formal tasks with recorded BFM0 z and reconstructed Teacher z/p."""

import argparse
import csv
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace


ROOT = Path.cwd() if "BFM0LP_PZ_CASE" in os.environ else Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def capture():
    import numpy as np
    from humanoidverse.agents.buffers.object_state import ObjectStateRecorder
    from humanoidverse.bfm0_latent_projection import ProjectionEvaluation, digest

    trial = Path(os.environ["BFM0LP_PZ_CASE"])
    task = os.environ["BFM0LP_PZ_TASK"]
    reference = json.loads((trial / "evaluation/bfm0lp_evaluation.json").read_text())
    with np.load(trial / "evaluation/bfm0lp_closed_loop_latents.npz") as archive:
        recorded = {key: archive[key] for key in archive.files}
    trace_name = "session.csv" if task == "carry_box" else "rollout.csv"
    trace = read_csv(next((trial / "native_rollout").glob(f"*/{trace_name}")))
    holder = SimpleNamespace(actor_prompt=None, actor_calls=0, main_actor_calls=0, awaiting_prompt=False)
    teacher_z, teacher_p, phases, modes, goal_distance, frame_steps = [], [], [], [], [], []
    box_upright, object_speed = [], []
    target_error = position_error = 0.0
    entry = {"push_box": "two_stage_timed_acquire_sim2sim.py", "carry_box": "z_aware_height_banded_sim2sim.py",
             "kick_box": "kick_box_sim2sim.py"}[task]
    module = runpy.run_path(str(ROOT / "tasks" / task / entry), run_name="bfm0lp_pz_capture")
    if task == "carry_box":
        runtime = module["_load_controller_stack"](module["_load_rolling_guard"]())
        module["_install_platform_collision_filter"](runtime)
        if module["_env_enabled"]("UFO_Z3D_RANDOM_HEIGHT_RESET"):
            module["_install_random_height_reset"](runtime)
        module["_install_height_banded_controller"](runtime)
        controller = runtime.PhaseController
    elif task == "kick_box":
        runtime = module["module"]
        controller = runtime.DirectPushController
    else:
        runtime, controller = module["runtime"], module["controller"]
    original_load = runtime.load_model_from_checkpoint_dir
    original_latent = controller.latent
    original_annotate = runtime._annotate_video_frame
    original_factory = ProjectionEvaluation.from_environment

    def capture_prompt(actor, inputs):
        holder.actor_calls += 1
        if holder.awaiting_prompt:
            ObjectStateRecorder._capture_actor_prompt(holder, actor, inputs)
            holder.main_actor_calls += 1
            holder.awaiting_prompt = False

    def load_policy(*args, **kwargs):
        policy = original_load(*args, **kwargs)
        holder.policy = policy
        holder.hook = policy._actor.register_forward_pre_hook(capture_prompt)
        holder.frozen_before = digest((policy._actor, policy._backward_map, policy._obs_normalizer))
        return policy

    def latent(self, policy, observation, metrics, **kwargs):
        holder.awaiting_prompt = False
        holder.phase = self.phase
        result = original_latent(self, policy, observation, metrics, **kwargs)
        holder.task_z, holder.mode = result[1], result[2]
        holder.goal_distance = float(metrics["goal_distance"])
        holder.box_upright = float(metrics["box_upright"])
        holder.object_speed = float(metrics["object_speed"])
        holder.controller = self
        holder.awaiting_prompt = True
        return result

    def project_saved(self, observation, teacher_final_q_target):
        nonlocal target_error
        index = self.steps
        holder.step = index
        target_error = max(target_error, float(np.max(np.abs(teacher_final_q_target - recorded["teacher_q_target"][index]))))
        if target_error > 1e-6 or holder.phase != trace[index]["phase_before"]:
            raise RuntimeError(f"Teacher reconstruction differs from original at control step {index}: {target_error}")
        teacher_z.append(holder.task_z[0].detach().cpu().numpy().copy())
        teacher_p.append(holder.actor_prompt[0].detach().cpu().numpy().copy())
        phases.append(holder.phase)
        modes.append(holder.mode)
        address = int(self.model.jnt_qposadr[self.model.joint(runtime.BOX_JOINT_NAME).id])
        distance = np.linalg.norm(self.data.qpos[address:address + 3] - self.goal) if task == "carry_box" else holder.goal_distance
        goal_distance.append(float(distance))
        box_upright.append(holder.box_upright)
        object_speed.append(holder.object_speed)
        raw = recorded["raw_action"][index]
        return np.clip(raw * self.normalize, -self.action_clip, self.action_clip), recorded["q_target"][index].copy()

    def observe_saved(self, metrics, control, *, goal_height):
        nonlocal position_error
        index = self.steps
        base = self.data.xpos[self.model.body("pelvis").id]
        box_address = int(self.model.jnt_qposadr[self.model.joint(runtime.BOX_JOINT_NAME).id])
        actual = np.r_[base, self.data.qpos[box_address:box_address + 3]]
        expected = np.array([float(trace[index][key]) for key in ("root_x", "root_y", "root_z", "box_x", "box_y", "box_z")])
        position_error = max(position_error, float(np.max(np.abs(actual - expected))))
        complete = ProjectionEvaluation.observe(self, metrics, control, goal_height=goal_height)
        if self.steps % 500 == 0:
            print(f"[bfm0lp-pz] steps={self.steps} teacher_q_error={target_error:.3g} position_error={position_error:.3g}", flush=True)
        return complete

    def close_saved(self, termination_reason, metrics=None):
        if self.closed:
            return
        self.closed = True
        if termination_reason not in ("task_complete", "max_steps", "normal_exit"):
            return
        if self.steps != reference["steps"] or holder.main_actor_calls != self.steps:
            raise RuntimeError("Incomplete replay or unexpected number of Teacher Actor calls")
        if position_error > 1e-6 or bool(self.success) != reference["success"]:
            raise RuntimeError("Replayed dynamics or success differs from original")
        after = digest((holder.policy._actor, holder.policy._backward_map, holder.policy._obs_normalizer))
        if after != holder.frozen_before:
            raise RuntimeError("Teacher parameters changed during reconstruction")
        np.savez_compressed(self.output / "bfm0lp_pz_vectors.npz", teacher_z=np.asarray(teacher_z),
                            teacher_p=np.asarray(teacher_p), bfm0_z=recorded["z"], phase=np.asarray(phases),
                            mode=np.asarray(modes), goal_distance=np.asarray(goal_distance),
                            box_upright=np.asarray(box_upright), object_speed=np.asarray(object_speed))
        # Keep replay paths relative to the case directory so the experiment can move as a unit.
        case_dir = self.output.parent
        metadata = {
            "task": task, "seed": int(os.environ["SCENE_SEED"]), "success": reference["success"], "steps": self.steps,
            "source_trial": os.path.relpath(trial, case_dir),
            "source_commit": reference["commit"], "physics_sha256": self.physics_sha256,
            "visualizer_sha256": os.environ["BFM0LP_PZ_CODE_SHA256"],
            "teacher_q_target_max_error_rad": target_error, "world_position_max_error_m": position_error,
            "teacher_frozen_sha256_before": holder.frozen_before, "teacher_frozen_sha256_after": after,
            "teacher_actor_calls": holder.actor_calls, "main_actor_calls": holder.main_actor_calls,
            "bfm0_frozen_sha256": reference["frozen_sha256_after"], "frame_steps": frame_steps,
            "teacher_z_p_source": "recomputed by frozen Teacher in the original launcher on the recorded BFM0 trajectory",
            "bfm0_z_source": "original recorded optimized latent; BFM0 Actor prompt p equals z because LOGO is off",
            "alignment": "frame_steps indexes the action-row P/Z/phase_before producing each post-step video frame",
            "argv": sys.argv[1:], "raw_video": os.path.relpath(holder.args.output_path, case_dir),
            "fps": holder.args.video_fps,
            "capture_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "distance_kind": "3D" if task == "carry_box" else "XY",
            "distance_threshold_m": float(holder.controller.terminal_radius) if task == "carry_box" else float(holder.args.push_success_distance),
            "distance_gate_note": "distance only; physical success also requires speed, upright and hold window",
        }
        (self.output / "bfm0lp_pz_metadata.json").write_text(json.dumps(metadata, indent=2))
        print("[bfm0lp-pz] reconstructed", json.dumps({key: metadata[key] for key in ("seed", "success", "steps", "teacher_q_target_max_error_rad", "world_position_max_error_m")}), flush=True)

    def factory(cls, *args, **kwargs):
        evaluation = original_factory(*args, **kwargs)
        if evaluation.physics_sha256 != reference["physics_sha256"]:
            raise RuntimeError("Replay physics differs from original")
        for key in ("initial_qpos", "initial_qvel", "initial_mocap_pos", "initial_mocap_quat", "goal"):
            actual = np.asarray(getattr(evaluation, key))
            if not np.allclose(actual, np.asarray(reference[key]).reshape(actual.shape), rtol=0, atol=1e-9):
                raise RuntimeError(f"Replay initial {key} differs from original")
        evaluation.project_enabled = True
        evaluation.project = MethodType(project_saved, evaluation)
        evaluation.observe = MethodType(observe_saved, evaluation)
        evaluation.close = MethodType(close_saved, evaluation)
        return evaluation

    def annotate(frame, label):
        frame_steps.append(holder.step)
        return original_annotate(frame, label)

    runtime.load_model_from_checkpoint_dir = load_policy
    controller.latent = latent
    runtime._annotate_video_frame = annotate
    ProjectionEvaluation.from_environment = classmethod(factory)
    holder.args = runtime.parse_args()
    try:
        runtime.run(holder.args)
    finally:
        if hasattr(holder, "hook"):
            holder.hook.remove()


def render(output, episodes):
    import imageio_ffmpeg
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mediapy as media
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 18)
    small = ImageFont.truetype(font_path, 14)
    title_font = ImageFont.truetype(font_path, 23)
    keys = ("teacher_z", "teacher_p", "bfm0_z")
    colors = ("#73c5ff", "#ffb76b", "#76e4a0")
    palettes = plt.get_cmap("coolwarm")
    limits = {key: float(np.quantile(np.abs(np.concatenate([data[key] for _, data, _ in episodes])), .995)) for key in keys}
    phase_names = sorted({str(phase) for _, data, _ in episodes for phase in data["phase"]})
    phase_colors = dict(zip(phase_names, plt.get_cmap("tab10").colors))
    for directory, data, meta in episodes:
        n = len(data["bfm0_z"])
        times = np.arange(n) * .02
        norms = {key: np.linalg.norm(data[key], axis=1) for key in keys}
        changes = {key: np.r_[0., np.linalg.norm(np.diff(data[key], axis=0), axis=1)] for key in keys}
        with plt.style.context("dark_background"):
            fig, axes = plt.subplots(1, 2, figsize=(12.8, 2.3), dpi=100)
            fig.subplots_adjust(left=.055, right=.98, bottom=.23, top=.81, wspace=.22)
            ax = axes[0]
            ax.plot(times, data["goal_distance"], color="#73c5ff", lw=1.4)
            threshold = meta["distance_threshold_m"]
            ax.axhline(threshold, color="#76e4a0", ls="--", lw=1, label=f"distance gate {threshold:g}m (partial criterion)")
            ax.set(title=f"{meta['distance_kind']} goal error / action phase", ylabel="m", xlabel="simulation time (s)", xlim=(0, n*.02))
            ax.legend(fontsize=7, loc="upper right")
            start = 0
            for stop in range(1, n+1):
                if stop == n or data["phase"][stop] != data["phase"][start]:
                    ax.axvspan(times[start], stop*.02, color=phase_colors[str(data["phase"][start])], alpha=.12)
                    start = stop
            for key, color, label in zip(keys, colors, ("Teacher z", "Teacher p", "BFM0 z/p")):
                axes[1].plot(times, changes[key], color=color, lw=.65, label=label)
            axes[1].set(title="Latent change from previous control step (L2)", ylabel="L2", xlabel="simulation time (s)", xlim=(0, n*.02))
            axes[1].legend(fontsize=7, loc="upper right")
            fig.canvas.draw()
            plot = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
            boxes = [(a.bbox.x0, 230-a.bbox.y1, a.bbox.x1, 230-a.bbox.y0) for a in axes]
            plt.close(fig)
        outcome = "SUCCESS" if meta["success"] else "FAILURE"
        task_name = meta["task"].removesuffix("_box")
        video = output / f"bfm0lp_{task_name}_seed{meta['seed']}_{outcome.lower()}_pz.mp4"
        preview = output / f"bfm0lp_{task_name}_seed{meta['seed']}_{outcome.lower()}_pz_preview.jpg"
        raw_video = directory / meta["raw_video"]
        with media.VideoReader(str(raw_video)) as reader, media.VideoWriter(video, shape=(960, 1280), fps=meta["fps"], ffmpeg_args=["-threads", "1"]) as writer:
            for frame_index, scene in enumerate(reader):
                step = meta["frame_steps"][frame_index]
                canvas = Image.new("RGB", (1280, 960), (12, 15, 21))
                canvas.paste(Image.fromarray(scene), (0, 90))
                canvas.paste(plot, (0, 730))
                draw = ImageDraw.Draw(canvas)
                status_color = (118, 228, 160) if meta["success"] else (255, 170, 110)
                draw.text((14, 6), f"{outcome} | {task_name.title()} seed {meta['seed']} | recorded-action replay", font=title_font, fill=status_color)
                draw.text((14, 36), f"Step {step}/{n-1} | action t={step*.02:.2f}s -> scene t={(step+1)*.02:.2f}s | phase: {data['phase'][step]}", font=font, fill="white")
                draw.text((14, 63), "mode: " + str(data["mode"][step]), font=small, fill=(200, 205, 215))
                for column, key in enumerate(keys):
                    x = 648 + column*210
                    heading = ("Teacher z [256]", "Teacher p [256]", "BFM0 z = p [256]")[column]
                    draw.text((x, 105), heading, font=font, fill=colors[column])
                    draw.text((x, 131), "recomputed" if column < 2 else "original recorded", font=small, fill="white")
                    limit = limits[key]
                    rgb = np.uint8(palettes(np.clip((data[key][step].reshape(16,16)/limit+1)/2,0,1))[..., :3]*255)
                    heat = Image.fromarray(rgb).resize((192, 192), Image.Resampling.NEAREST)
                    canvas.paste(heat, (x, 158))
                    draw.text((x, 360), f"color range +/-{limit:.2f}", font=small, fill=(200, 205, 215))
                    draw.text((x, 390), f"L2 norm: {norms[key][step]:.4f}", font=small, fill="white")
                    draw.text((x, 414), f"step delta: {changes[key][step]:.4f}", font=small, fill="white")
                    draw.text((x, 448), "raw dimensions 0..7", font=small, fill=colors[column])
                    for dim in range(8):
                        draw.text((x, 474+dim*23), f"{dim:03d}   {data[key][step,dim]:+.5f}", font=font, fill="white")
                draw.rectangle((8, 655, 632, 722), fill=(12, 15, 21))
                draw.text((18, 663), f"{meta['distance_kind']} goal error before action: {data['goal_distance'][step]:.4f} m", font=font, fill="white")
                draw.text((18, 693), f"Box upright: {data['box_upright'][step]:.4f} | speed: {data['object_speed'][step]:.4f} m/s", font=font, fill="white")
                for x0,y0,x1,y1 in boxes:
                    x = x0+(x1-x0)*(step*.02)/(n*.02)
                    draw.line((x,y0+730,x,y1+730), fill="white", width=2)
                writer.add_image(np.asarray(canvas))
                if frame_index == min(250, len(meta["frame_steps"])-1):
                    canvas.save(preview)
        meta["dashboard_video"] = os.path.relpath(video, directory)
        meta["heatmap_limits"] = limits
        meta["display"] = "full 256D heatmaps (row-major 16x16), first 8 raw dimensions, L2 norms/deltas; no cross-model latent similarity asserted"
        (directory / "latents/bfm0lp_pz_metadata.json").write_text(json.dumps(meta, indent=2))
        print("[bfm0lp-pz] dashboard", video, flush=True)


def main():
    import numpy as np

    run_dir = ROOT / "runs/plbc_v0"
    default_seeds = {
        "push_box": [1004728, 1004731],
        "carry_box": [1014729, 1014730],
        "kick_box": [1024728, 1024729],
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(default_seeds), default="push_box")
    parser.add_argument("--evaluation-root", type=Path, default=run_dir / "01_bfm0_projection")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    source = globals().get("__bfm0lp_source__") or Path(__file__).read_text()
    code_hash = hashlib.sha256(source.encode()).hexdigest()
    output = (args.output_dir or args.evaluation_root / "vedio" / args.task / code_hash[:8]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    episodes = []
    for seed in args.seeds or default_seeds[args.task]:
        case = args.evaluation_root.resolve() / args.task / f"bfm0lp_seed_{seed}"
        trial = case / "bfm0"
        result = json.loads((trial / "evaluation/bfm0lp_evaluation.json").read_text())
        if not result["valid"]:
            raise ValueError(f"Only complete valid trials can be visualized: {trial}")
        outcome = "success" if result["success"] else "failure"
        directory = output / f"{outcome}_seed{seed}"
        directory.mkdir(exist_ok=True)
        metadata = directory / "latents/bfm0lp_pz_metadata.json"
        if not metadata.exists():
            environment = dict(os.environ, **json.loads((trial / "bfm0lp_scenario.json").read_text()))
            environment.update({
                "CONTROLLER_SCRIPT": "-", "HEADLESS": "1", "VIEWER": "0", "SAVE_MP4": "1",
                "MAX_STEPS": str(result["steps"]), "RENDER_SIZE": "640", "VIDEO_FPS": "25", "VIDEO_LABEL": "",
                "MUJOCO_GL": "egl", "MUJOCO_GL_BACKEND": "egl", "MUJOCO_EGL_DEVICE_ID": "0",
                "UFO_PUSH_DEVICE": "cpu", "UFO_PUSH_CUDA_VISIBLE_DEVICES": "GPU-10ed0e9a-8f65-2a85-4417-cfe2df128894",
                "UFO_D435I_CAPTURE": "0", "UFO_COLLECT_OBJECT_STATE": "0", "OUTPUT_ROOT": str(directory),
                "RELOCATE_AFTER_SECONDS": "1000000", "UFO_BFM0_PROJECT": "0", "UFO_BFM0_EVAL_DIR": str(directory / "latents"),
                "BFM0LP_PZ_CASE": str(trial), "BFM0LP_PZ_CODE_SHA256": code_hash,
                "BFM0LP_PZ_TASK": args.task, "SCENE_DIR": str(directory / "scene"), "RECORD_TAG": "native",
                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT),
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            })
            print("[bfm0lp-pz] reconstruct", outcome, seed, flush=True)
            launcher = ROOT / "tasks" / args.task / "run_interactive.sh"
            command = ["nice", "-n", "15", "bash", str(launcher), "native"]
            if args.task == "carry_box":
                # Carry has no CONTROLLER_SCRIPT option. Keep its launcher arguments
                # and scene preparation, replacing only the final Python entry in memory.
                launch_source = launcher.read_text().replace('${BASH_SOURCE[0]}', "$0")
                launch_source = launch_source.replace('.venv/bin/python "${script_dir}/z_aware_height_banded_sim2sim.py"', '.venv/bin/python -')
                command = ["nice", "-n", "15", "bash", "-c", launch_source, str(launcher)]
            with (directory / "bfm0lp_capture.log").open("w") as log:
                process = subprocess.run(command,
                                         cwd=ROOT, env=environment, input=source, text=True, stdout=log, stderr=subprocess.STDOUT)
            if process.returncode:
                raise RuntimeError(f"Replay failed; inspect {directory / 'bfm0lp_capture.log'}")
        meta = json.loads(metadata.read_text())
        if meta["visualizer_sha256"] != code_hash:
            raise ValueError("Output belongs to another visualizer revision; use a new output directory")
        with np.load(directory / "latents/bfm0lp_pz_vectors.npz") as archive:
            data = {key: archive[key] for key in archive.files}
        episodes.append((directory, data, meta))
    render(output, episodes)


if __name__ == "__main__":
    if "BFM0LP_PZ_CASE" in os.environ:
        capture()
    else:
        main()
