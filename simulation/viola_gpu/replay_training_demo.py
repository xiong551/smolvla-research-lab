"""Replay one recorded real success to diagnose the nominal motor mapping."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pyarrow.parquet as pq
from gpu_sim import GpuViolaSim, ROOT, SOURCE
from exp1_policy import MotorMapping

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=ROOT/"results/recorded_demo_replay")
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError("Reuse the prior diagnostic; do not overwrite it")
(args.output/"frames").mkdir(parents=True)
sim = GpuViolaSim()
mapping = MotorMapping(SOURCE/"calibration.official_nominal.json", allow_official_nominal=True)
dataset = SOURCE/"diagnostics_20261205/training_data.parquet"
demo = [r for r in pq.read_table(dataset).to_pylist() if r["episode_index"] == 0]
sim.reset(seed=2026120512)
q, opening = mapping.action(demo[0]["observation.state"])
positions = sim.d.qpos.numpy()
positions[0, :6] = q
positions[0, 6:8] = -.03*(1-opening)
sim.d.qpos.assign(positions)
sim.d.qvel.zero_()
sim.finger_target = positions[0, 6:8].copy()
sim.d.ctrl.assign(np.r_[q, sim.finger_target].astype(np.float32)[None, :])
before = sim.observation()
sim.save_image(before, args.output/"initial.png")
rows = []
started = time.perf_counter()
for i, row in enumerate(demo):
    target, grip = mapping.action(row["action"])
    obs = sim.step(target, grip)
    rows.append({"recorded_frame": row["frame_index"], "recorded_motor_action": row["action"], "observation": sim.without_image(obs)})
    sim.save_image(obs, args.output/"frames"/f"{i+1:04d}.png")
sim.save_image(obs, args.output/"final.png")
report = {"scope": "recorded_real_success_replayed_under_nominal_mapping_and_reconstructed_layout", "neural_model_used": False, "recorded_episode": 0, "source_real_demonstration_success": True, "simulator_success": obs["success"], "ever_lifted": obs["ever_lifted"], "wall_seconds": time.perf_counter()-started, "control_steps": len(rows), "simulated_seconds": obs["sim_time"]-before["sim_time"], "source_data_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(), "mapping_sha256": mapping.sha256, "physics_device": str(sim.d.qpos.device), "render_device": str(sim.rc.rgb_data.device), "initial": sim.without_image(before), "final": sim.without_image(obs), "caveat": "Not a policy test. A failure indicates at least one mapping/layout/dynamics mismatch; it cannot isolate those factors by itself."}
(args.output/"report.json").write_text(json.dumps(report, indent=2))
(args.output/"observations.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
(args.output/"script_source.py").write_bytes(Path(__file__).read_bytes())
print(json.dumps({k:v for k,v in report.items() if k not in ["initial", "final"]}, indent=2), flush=True)
