"""Exercise CUDA scene mechanisms and replay a recorded real demonstration."""
import argparse
import json
from pathlib import Path
import sys
import time
import hashlib
import numpy as np
import pyarrow.parquet as pq
from gpu_sim import GpuViolaSim, ROOT, SOURCE

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=ROOT/"results/validation_v1")
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError("Preserve previous validation")
args.output.mkdir(parents=True)
sim = GpuViolaSim()
stages = []


def stage(name, module_name, extra=()):
    import importlib
    mod = importlib.import_module(module_name)
    mod.ViolaSim = lambda *a, **kw: sim
    path = args.output/name
    sys.argv = [module_name, "--output", str(path), *extra]
    mod.main()
    report = json.loads((path/"report.json").read_text())
    passed = bool(report.get("grasp_lift_passed") and report.get("placement_success")) if name == "scripted_grasp" else report.get("passed", False)
    stages.append({"stage": name, "passed": passed, "path": str(path), "wall_seconds": report["wall_seconds"]})
    (args.output/"progress.json").write_text(json.dumps({"stages": stages}, indent=2))
    return passed


if stage("smoke", "smoke") and stage("tray", "check_tray"):
    stage("scripted_grasp", "check_grasp", ["--gripper-open", "0", "--release-xy", ".32", "-.075"])

if len(stages) == 3 and all(s["passed"] for s in stages):
    from exp1_policy import MotorMapping
    mapping = MotorMapping(SOURCE/"calibration.official_nominal.json", allow_official_nominal=True)
    table = pq.read_table(SOURCE/"diagnostics_20261205/training_data.parquet")
    demo = [r for r in table.to_pylist() if r["episode_index"] == 0]
    out = args.output/"recorded_demonstration_replay"
    out.mkdir()
    (out/"frames").mkdir()
    sim.reset(seed=2026120508)
    q, opening = mapping.action(demo[0]["observation.state"])
    initial = sim.d.qpos.numpy()
    initial[0, :6] = q
    initial[0, 6:8] = -.03*(1-opening)
    sim.d.qpos.assign(initial)
    sim.d.qvel.zero_()
    sim.d.ctrl.assign(np.r_[q, initial[0, 6:8]].astype(np.float32)[None, :])
    before = sim.observation()
    sim.save_image(before, out/"initial.png")
    rows = []
    started = time.perf_counter()
    for i, row in enumerate(demo):
        target_q, gripper = mapping.action(row["action"])
        obs = sim.step(target_q, gripper)
        sim.save_image(obs, out/"frames"/f"{i+1:04d}.png")
        rows.append({"recorded_frame": row["frame_index"], "recorded_motor_action": row["action"], "observation": sim.without_image(obs)})
    sim.save_image(obs, out/"final.png")
    report = {"scope": "recorded_successful_real_demonstration_replayed_with_nominal_mapping_not_a_neural_policy_trial", "model_used": False, "steps": len(rows), "success_in_reconstructed_scene": obs["success"], "ever_lifted": obs["ever_lifted"], "wall_seconds": time.perf_counter()-started, "initial": sim.without_image(before), "final": sim.without_image(obs), "mapping_sha256": mapping.sha256, "conclusion_boundary": "Failure here indicates at least one mismatch in mapping/layout/dynamics; it does not identify which in isolation."}
    (out/"observations.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
    (out/"report.json").write_text(json.dumps(report, indent=2))
    stages.append({"stage": "recorded_demo_replay", "path": str(out), "success": obs["success"], "wall_seconds": report["wall_seconds"]})

manifest = {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ["build_scene.py", "gpu_sim.py", "validate_scene.py", "generated/scene.xml", "generated/task.json"]}
(args.output/"source_manifest.json").write_text(json.dumps(manifest, indent=2))
report = {"scope": "cuda_scene_functional_validation_and_mapping_diagnostic", "stages": stages, "physics_device": str(sim.d.qpos.device), "render_device": str(sim.rc.rgb_data.device), "neural_model_evaluated": False, "runtime_checks_passed": len(stages) >= 3 and all(r["passed"] for r in stages[:3])}
(args.output/"report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
