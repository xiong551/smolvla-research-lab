"""Frozen one-seed, three-size diagnostic with CUDA model/physics/rendering."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import shutil
import fcntl
import numpy as np
import torch
import mujoco
import mujoco_warp as mw
import warp as wp
from gpu_sim import GpuViolaSim, ROOT, SOURCE
from build_scene import build
sys.path.insert(0, str(SOURCE.parent/"src/lerobot-official/src"))
from exp1_policy import ExperimentOnePolicy

SEED = 2026120506
MAX_STEPS = 225
SIZES = [.030, .036, .040]
WEIGHT_SHA = "e079482d76e10254e0b4a9c228f12dfcf35d20bbd547bf3115c02d574d0af86f"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"results/size_diagnostic_v1")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the completed or interrupted diagnostic")
    prerequisite = json.loads((ROOT/"results/scripted_grasp_v8/report.json").read_text())
    if not prerequisite.get("grasp_lift_passed") or not prerequisite.get("placement_success"):
        raise RuntimeError("GPU scene must first pass physical grasp and placement")
    corrections = json.loads((ROOT/"results/render_and_goal_corrections/report.json").read_text())
    if not corrections["passed"]:
        raise RuntimeError("Dynamic RGB updates and release scoring must pass before model evaluation")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.32)
    registry = json.loads((ROOT/"seed-model-registry.snapshot.json").read_text(encoding="utf-8-sig"))
    manifest = {n:sha(ROOT/n) for n in ["build_scene.py", "gpu_sim.py", "run_size_diagnostic.py"]}
    (args.output/"source_sha256.json").write_text(json.dumps(manifest, indent=2))
    (args.output/"runner_source.py").write_bytes(Path(__file__).read_bytes())
    planned = []
    for size in SIZES:
        scene_dir = args.output/f"scene_{round(size*1000)}mm"
        scene = build(SOURCE, scene_dir, size)
        spec = {"checkpoint_archive_sha256": WEIGHT_SHA, "mapping_sha256": sha(SOURCE/"calibration.official_nominal.json"), "scene_xml_sha256": sha(scene), "scene_task_sha256": sha(scene_dir/"task.json"), "environment_dynamics_sha256": manifest["gpu_sim.py"], "backend": {"mujoco": mujoco.__version__, "mujoco_warp": mw.__version__, "warp": wp.__version__}, "cube_size_m": size, "cube_mass_kg_fixed": .025, "max_control_steps": MAX_STEPS, "flow_steps": 10, "action_chunk_size": 50, "execution_prefix": 10, "control_dt": 1/15, "model_device": "cuda:0", "physics_device": "cuda:0", "render_device": "cuda:0"}
        mid = "EXP1-MJWARP-"+hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
        key = f"{mid}|{SEED}"
        complete = []
        for result in (ROOT/"results").glob("**/episode.json"):
            row = json.loads(result.read_text())
            if row.get("combination_key") == key and row.get("completed"):
                complete.append(str(result))
        planned.append({"size_m": size, "scene_dir": str(scene_dir), "model_id": mid, "combination_key": key, "specification": spec, "already_registered": key in registry["combinations"], "previous_complete_results": complete})
    (args.output/"preregistered.json").write_text(json.dumps({"seed": SEED, "sizes_m": SIZES, "scope": "single_seed_development_diagnostic_not_stable_success_rate", "control_rule": "Only cube edge length and its vertical spawn clearance vary; mass, XY, model, camera, mapping and controller fixed", "planned": planned, "source_version": manifest}, indent=2))
    policy = None
    completed = []
    for plan in planned:
        if plan["already_registered"] or plan["previous_complete_results"]:
            completed.append({**plan, "status": "reused"})
            continue
        label = f"{round(plan['size_m']*1000)}mm"
        out = args.output/label
        (out/"frames").mkdir(parents=True)
        for n in ["scene.xml", "task.json"]:
            shutil.copyfile(Path(plan["scene_dir"])/n, out/n)
        (out/"mapping_snapshot.json").write_bytes((SOURCE/"calibration.official_nominal.json").read_bytes())
        (out/"source_sha256.json").write_text(json.dumps(manifest, indent=2))
        report = {"model_id": plan["model_id"], "combination_key": plan["combination_key"], "seed": SEED, "cube_size_m": plan["size_m"], "specification": plan["specification"], "scope": "size_only_single_seed_development_diagnostic", "completed": False, "success": False, "control_steps": 0, "device": "cuda:0", "gpu_used": True, "real_robot_calibration_matched": False, "weights_modified": False}
        rows = []
        try:
            (args.output/"progress.json").write_text(json.dumps({"stage": "loading_scene", "size": label, "completed": completed}, indent=2))
            start = time.perf_counter()
            sim = GpuViolaSim(scene_dir=plan["scene_dir"])
            report["scene_startup_seconds"] = time.perf_counter()-start
            if policy is None:
                start = time.perf_counter()
                policy = ExperimentOnePolicy(SOURCE/"models/pretrained_model", SOURCE/"calibration.official_nominal.json", SOURCE.parent/"models/smolvlm_config", device="cuda", allow_official_nominal=True)
                torch.cuda.synchronize()
                report["model_load_seconds"] = time.perf_counter()-start
            else:
                report["model_load_seconds"] = 0
                report["model_reused_from_first_size"] = True
            policy.reset()
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            start = time.perf_counter()
            obs = sim.reset(seed=SEED)
            sim._physics_graph(round(sim.cfg["control_dt"]/sim.cfg["physics_dt"]))
            report["reset_and_capture_seconds"] = time.perf_counter()-start
            initial_time = obs["sim_time"]
            initial_z = obs["block"]["xyz"][2]
            report["initial_observation"] = sim.without_image(obs)
            sim.save_image(obs, out/"initial.png")
            model_times, env_times, physics_times, render_times = [], [], [], []
            predictions = 0
            started = time.perf_counter()
            with (out/"steps.jsonl").open("w") as stream:
                for i in range(MAX_STEPS):
                    action = policy.select(obs)
                    obs = sim.step(action["q_rad"], action["gripper_open"])
                    predictions += int(action["generates_chunk"])
                    model_times.append(action["policy_pipeline_wall_seconds"])
                    env_times.append(obs["environment_wall_seconds"])
                    physics_times.append(obs["physics_wall_seconds"])
                    render_times.append(obs["render_wall_seconds"])
                    row = {"step": i+1, "action": action, "observation": sim.without_image(obs)}
                    rows.append(row)
                    stream.write(json.dumps(row)+"\n")
                    stream.flush()
                    sim.save_image(obs, out/"frames"/f"{i+1:04d}.png")
                    report["control_steps"] = i+1
                    if i % 20 == 0:
                        (args.output/"progress.json").write_text(json.dumps({"stage": "running", "size": label, "steps": i+1, "wall_seconds": time.perf_counter()-started, "block_xyz": obs["block"]["xyz"], "ever_lifted": obs["ever_lifted"], "completed": completed}, indent=2))
                    if obs["success"]:
                        report.update(success=True, termination="success")
                        break
                    if obs["block"]["xyz"][2] < .65:
                        report["termination"] = "block_left_table"
                        break
                else:
                    report["termination"] = "fixed_step_limit"
            torch.cuda.synchronize()
            wp.synchronize()
            report.update(completed=True, episode_wall_seconds=time.perf_counter()-started, simulated_episode_seconds=obs["sim_time"]-initial_time, model_predictions=predictions, model_pipeline_total_seconds=sum(model_times), environment_total_seconds=sum(env_times), physics_total_seconds=sum(physics_times), render_total_seconds=sum(render_times), final_observation=sim.without_image(obs), maximum_block_lift_m=max(r["observation"]["block"]["xyz"][2] for r in rows)-initial_z, ever_lifted=obs["ever_lifted"], timing_note="GPU model, physics and ray rendering; scene/model load and reset excluded; other GPU users remain active, not a dedicated benchmark")
            sim.save_image(obs, out/"final.png")
        except BaseException as exc:
            report["exception"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            (out/"episode.json").write_text(json.dumps(report, indent=2))
            if report["completed"]:
                (out/"episodes.jsonl").write_text(json.dumps(report, sort_keys=True)+"\n")
        completed.append({"size_m": plan["size_m"], "model_id": plan["model_id"], "combination_key": plan["combination_key"], "output": str(out), **{k:report[k] for k in ["success", "control_steps", "episode_wall_seconds", "maximum_block_lift_m", "ever_lifted", "model_predictions", "model_pipeline_total_seconds", "environment_total_seconds", "physics_total_seconds", "render_total_seconds"]}})
        del sim
        print(json.dumps(completed[-1]), flush=True)
    summary = {"scope": "three_sizes_one_seed_diagnostic_not_independent_success_rate", "seed": SEED, "complete": True, "sizes": completed, "source_sha256": manifest, "real_cube_dimensions_measured": False, "engine_migration_caveat": "GPU engine uses different contacts and ray appearance than the old Gazebo trial; compare sizes only within this run."}
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2))
    (args.output/"progress.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    (ROOT/"results").mkdir(exist_ok=True)
    with (ROOT/"results/gpu_evaluation.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
